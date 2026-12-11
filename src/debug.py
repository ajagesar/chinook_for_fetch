import pandas as pd
import numpy as np
from utils.helpers import ROOT, config
import pickle
import yaml
from pathlib import Path

def main():


    return


def check_nice_data():

    check_data()


    return


def check_data():

    train = pd.read_csv(ROOT + "data/intermediate/train_data_complete.csv")
    test = pd.read_csv(ROOT + "data/intermediate/test_data_complete.csv")
    all = pd.concat([train, test], ignore_index=True)

    return


def check_measurements_presplit(measurements):

    train = pd.read_csv(ROOT + "data/intermediate/train_data_complete.csv")
    test = pd.read_csv(ROOT + "data/intermediate/test_data_complete.csv")
    all = pd.concat([train, test], ignore_index=True)

    # meas_test = measurements.loc[measurements['person_id'].isin(test['person_id'])]

    meas_all = measurements.merge(all[['person_id', 'care_site_name']], on='person_id', how='left')

    # Group by target column (e.g., 'Category') and calculate missing percentage
    missing_by_group = (
        meas_all.groupby('care_site_name')
        .apply(lambda group: group.isnull().mean() * 100)
        .T  # Transpose to put features as rows
        .round(2)
    )

    print(missing_by_group)

    return


def check_ventilation_concepts(conn, root=".", yaml_path=None):
    vent_query = """
    WITH matched_events AS (
        SELECT 'measurement' AS source_table, measurement_concept_id AS concept_id
        FROM omop.measurement
        UNION ALL
        SELECT 'observation' AS source_table, observation_concept_id AS concept_id
        FROM omop.observation
        UNION ALL
        SELECT 'procedure_occurrence' AS source_table, procedure_concept_id AS concept_id
        FROM omop.procedure_occurrence
        UNION ALL
        SELECT 'device_exposure' AS source_table, device_concept_id AS concept_id
        FROM omop.device_exposure
    ),
    distinct_used AS (
        SELECT DISTINCT source_table, concept_id
        FROM matched_events
        WHERE concept_id IS NOT NULL AND concept_id <> 0
    )
    SELECT
        d.source_table,
        d.concept_id,
        c.concept_name,
        c.domain_id,
        c.vocabulary_id,
        c.standard_concept
    FROM distinct_used AS d
    JOIN omop.concept AS c
        ON d.concept_id = c.concept_id
    WHERE
        c.concept_name ILIKE '%ventilat%'
        OR c.concept_name ILIKE '%intubat%'
        OR c.concept_name ILIKE '%endotracheal%'
        OR c.concept_name ILIKE '%tracheostom%'
        OR c.concept_name ILIKE '%mechanical resp%'
        OR c.concept_name ILIKE '%peep%'
        OR c.concept_name ILIKE '%positive end-expiratory%'
        OR c.concept_name ILIKE '%tidal volume%'
        OR c.concept_name ILIKE '%cpap%'
        OR c.concept_name ILIKE '%bipap%'
        OR c.concept_name ILIKE '%non-invasive positive pressure%'
        OR c.concept_name ILIKE '%nippv%'
    ORDER BY d.source_table, c.concept_name;
    """

    print("Searching across OMOP event tables for ventilation concepts...")
    vent_concepts = pd.read_sql(sql=vent_query, con=conn)

    with pd.option_context(
        "display.max_rows",
        None,
        "display.max_columns",
        None,
        "display.width",
        None,
        "display.max_colwidth",
        None,
    ):
        print(vent_concepts.to_string(index=False))

    # Deduplicate by concept_id so each ID appears once in the YAML list
    unique_concepts = vent_concepts.drop_duplicates(subset=["concept_id"]).sort_values(
        by=["domain_id", "concept_name"]
    )
    vent_ids = [int(cid) for cid in unique_concepts["concept_id"].tolist()]
    print(f"\nFound {len(vent_ids)} unique Concept IDs:", vent_ids)

    # Write YAML with inline comments preserved
    lines = ["ventilation_concept_ids:"]
    for row in unique_concepts.itertuples(index=False):
        cid = int(row.concept_id)
        name = str(row.concept_name).replace("\n", " ").strip()
        domain = str(row.domain_id).strip()
        vocab = str(row.vocabulary_id).strip()
        lines.append(f"  - {cid}  # {name} | {domain} | {vocab}")

    out_path = Path(yaml_path) if yaml_path is not None else Path(root) / "data" / "raw" / "ventilated_concepts.yaml"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Saved ventilation concepts to {out_path.resolve()}")

    return vent_concepts, vent_ids


def check_raw_tables(conn):

    # # Query to find all Albumin concept IDs that actually exist in your measurement table
    # albumin_query = """
    # SELECT DISTINCT 
    #     m.measurement_concept_id, 
    #     c.concept_name,
    #     c.vocabulary_id,
    #     c.standard_concept
    # FROM omop.measurement AS m
    # JOIN omop.concept AS c 
    #     ON m.measurement_concept_id = c.concept_id
    # WHERE 
    #     c.domain_id = 'Measurement' AND
    #     c.concept_name ILIKE '%albumin%'
    # ORDER BY c.concept_name;
    # """

    # print("Searching for Albumin concept IDs...")
    # albumin_concepts = pd.read_sql(sql=albumin_query, con=conn)

    # # Display the findings
    # print(albumin_concepts)

    # # Extract list of IDs directly to pass into your `all_ids` list
    # albumin_ids = albumin_concepts["measurement_concept_id"].tolist()
    # print("\nFound Concept IDs:", albumin_ids)


    # Query to find FiO2 / fraction of inspired oxygen concept IDs in the measurement table
    fio2_query = """
    SELECT DISTINCT
        m.measurement_concept_id,
        c.concept_name,
        c.vocabulary_id,
        c.standard_concept
    FROM omop.measurement AS m
    JOIN omop.concept AS c
        ON m.measurement_concept_id = c.concept_id
    WHERE
        c.domain_id = 'Measurement'
        AND (
            c.concept_name ILIKE '%fio2%'
            OR c.concept_name ILIKE '%fi02%'
            OR c.concept_name ILIKE '%inspired oxygen%'
            OR c.concept_name ILIKE '%inhaled oxygen%'
            OR c.concept_name ILIKE '%fraction%'
        )
    ORDER BY c.concept_name;
    """

    print("Searching for FiO2 / Fraction Inspired Oxygen concept IDs...")
    fio2_concepts = pd.read_sql(sql=fio2_query, con=conn)

    # Display the findings
    print(fio2_concepts)

    # Extract list of IDs directly to pass into your `all_ids` list
    fio2_ids = fio2_concepts["measurement_concept_id"].tolist()
    print("\nFound Concept IDs:", fio2_ids)

    return


if __name__=="__main__":
    main()