from utils.helpers import ROOT, config, impute_dataframe
import pandas as pd
import numpy as np
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, IterativeImputer
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import RobustScaler

from tableone import TableOne

def main():

    if config['use_validation_set'] == True:
        X_train, X_validate, X_test = load_data()

    else:
        X_train, X_test = load_data()

    if config['splitting_method']['nice'] == True:

        X_test_noncabg = pd.read_csv(ROOT + 'data/intermediate/X_test_noncabg.csv')

        X_test_cabg = pd.read_csv(ROOT + 'data/intermediate/X_test_cabg.csv')

        get_table_1()

        if config['scaling_method']['robust'] == True:
            X_train, X_test, X_test_cabg, X_test_noncabg = scale(
                X_train=X_train, 
                X_test=X_test,
                X_test_cabg=X_test_cabg, 
                X_test_noncabg=X_test_noncabg
            )

        impute(X_train=X_train, X_test=X_test, X_test_cabg=X_test_cabg, X_test_noncabg=X_test_noncabg)

    else:

        if config['scaling_method']['robust'] == True:
            X_train, X_test, _, _ = scale(X_train=X_train, X_test=X_test)
        
        impute(X_train=X_train, X_test=X_test)

    if config['oversample'] == True:
        oversample()

    return


def load_data():


    # load data
    X_train = pd.read_csv(ROOT + 'data/intermediate/X_train.csv')
    X_test = pd.read_csv(ROOT + 'data/intermediate/X_test.csv')

    if config['use_validation_set'] == True:
        X_validate = pd.read_csv(ROOT + 'data/intermediate/X_validate.csv')
        return X_train, X_validate, X_test

    else:
        return X_train, X_test
    

def get_table_1():

    train = pd.read_csv(ROOT + "data/intermediate/train_data_complete.csv")
    test = pd.read_csv(ROOT + "data/intermediate/test_data_complete.csv")

    # exclude values that were imputed with the config reference value
    train = mask_imputed_values(train)
    test = mask_imputed_values(test)
    
    train['split'] = 'Train'
    test['split'] = 'Evaluation'
    combined = pd.concat([train, test], ignore_index=True)

    columns = [
        # 'admitted_from_source_value', 
        'care_site_name', 
        'gender',
        # 'admission_origin_or_pacu',
        # 'admission_origin_transfer',
        # 'admission_origin_floor',
        # 'admission_origin_ctc',
        'in_icu_death',
        'height',
        'weight',
        'albumin',
        'base_excess',
        'bicarbonate',
        'bilirubin',
        'chloride',
        'creatinine',
        'crp',
        'diastolic_pressure',
        'fio2',
        'glucose',
        'heart_rate',
        'hematocrit',
        'hemoglobin',
        'ionized_calcium',
        'lactate',
        'map',
        'paco2',
        'pao2',
        'ph',
        'potassium',
        'respiratory_rate',
        'sodium',
        'systolic_pressure',
        'temperature',
        'thrombocytes',
        'troponin',
        'urea',
        'urine_output',
        'ventilated',
        'wbc',
        'aado2'
    ]
    
    categorical = [
        # 'admitted_from_source_value', 
        'care_site_name', 
        'gender',
        # 'admission_origin_or_pacu',
        # 'admission_origin_transfer',
        # 'admission_origin_floor',
        # 'admission_origin_ctc',
        'in_icu_death',
        'ventilated'
    ]

    groupby = 'split'
    # nonnormal = ['bmi']  # Renders as Median [IQR]

    mytable = TableOne(combined, columns=columns, categorical=categorical, 
                       groupby=groupby, pval=True)
    
    print(mytable.tabulate(tablefmt="github"))
    mytable.to_csv(ROOT + "data/final/tables/table_1.csv")
    mytable.to_html(ROOT + "data/final/tables/table_1.html")
    mytable.to_excel(ROOT + "data/final/tables/table_1.xlsx")

    ### alternative version of table 1 with median and IQR ###
    # List the continuous variables you want summarized with median/IQR
    nonnormal = [col for col in columns if col not in categorical]  
    # or explicitly list them, e.g. nonnormal = ['age', 'bmi', 'los']

    mytable = TableOne(
        combined,
        columns=columns,
        categorical=categorical,
        groupby=groupby,
        nonnormal=nonnormal,   # <-- forces median [IQR] for these vars
        pval=True,
        pval_test_name=True    # optional: shows which test was used (e.g. Kruskal-Wallis for nonnormal)
    )

    print(mytable.tabulate(tablefmt="github"))
    mytable.to_csv(ROOT + "data/final/tables/table_1_median.csv")
    mytable.to_html(ROOT + "data/final/tables/table_1_median.html")
    mytable.to_excel(ROOT + "data/final/tables/table_1_median.xlsx")

    return

def mask_imputed_values(df):
    """Set values that were imputed with a reference value back to NaN."""

    key = ['person_id', 'visit_start_datetime']

    mask = pd.read_csv(ROOT + 'data/intermediate/imputed_mask.csv')
    df = df.copy()

    # make sure the datetime key has the same dtype on both sides
    df['visit_start_datetime'] = pd.to_datetime(df['visit_start_datetime'], errors='coerce')
    mask['visit_start_datetime'] = pd.to_datetime(mask['visit_start_datetime'], errors='coerce')
    mask = mask.drop_duplicates(subset=key)

    # left merge keeps the row order of df; realign the index for boolean indexing
    aligned = df[key].merge(mask, how='left', on=key)
    aligned.index = df.index

    imputed_cols = [c for c in mask.columns if c not in key and c in df.columns]
    for col in imputed_cols:
        df.loc[aligned[col].eq(True), col] = np.nan

    # aado2 is derived from fio2, paco2 and pao2, so it is not a real value
    # if any of its inputs were imputed
    inputs = [c for c in ['fio2', 'paco2', 'pao2'] if c in imputed_cols]
    if 'aado2' in df.columns and inputs:
        df.loc[aligned[inputs].eq(True).any(axis=1), 'aado2'] = np.nan

    return df

def impute(X_train, X_test, X_test_cabg=None, X_test_noncabg=None):

    # impute data
    ## imputed whole data set with normal values. Now impute train set with multivariate imputation
    if (config['imputation_method']['median'] == True) and (config['imputation_method']['mice'] == True):
        print("Cannot execute imputation method, more than one method is specified as True")
        exit()

    elif config['imputation_method']['median'] == True:
        # function to impute with median

        ## fit imputer on train data
        imputer = SimpleImputer(missing_values=np.nan, strategy='median')
        imputer.fit(X_train)

        ## impute train and test data
        X_train_imputed = impute_dataframe(imputer=imputer, df=X_train)
        X_test_imputed = impute_dataframe(imputer=imputer, df=X_test)

        # also impute stratification on CABG model of APACHE
        if X_test_cabg is not None:
            X_test_cabg = impute_dataframe(imputer=imputer, df=X_test_cabg)
        if X_test_noncabg is not None:
            X_test_noncabg = impute_dataframe(imputer=imputer, df=X_test_noncabg)

    elif config['imputation_method']['mice'] == True:
        # function to impute with mice

        ## fit imputer on train data
        imputer = IterativeImputer(max_iter=1000)

        imputer.fit(X_train)

        ## impute train and test data
        X_train_imputed = impute_dataframe(imputer=imputer, df=X_train)
        X_test_imputed = impute_dataframe(imputer=imputer, df=X_test)

        # also impute stratification on CABG model of APACHE
        if X_test_cabg is not None:
            X_test_cabg = impute_dataframe(imputer=imputer, df=X_test_cabg)
        if X_test_noncabg is not None:
            X_test_noncabg = impute_dataframe(imputer=imputer, df=X_test_noncabg)
            
    else:
        X_train_imputed = X_train.copy()
        X_test_imputed = X_test.copy()

    X_train_imputed.to_csv(ROOT + 'data/intermediate/X_train_imputed.csv', index=False)
    X_test_imputed.to_csv(ROOT + 'data/intermediate/X_test_imputed.csv', index=False)

    if X_test_cabg is not None:
        X_test_cabg.to_csv(ROOT + 'data/intermediate/X_test_cabg.csv', index=False)
    if X_test_noncabg is not None:
        X_test_noncabg.to_csv(ROOT + 'data/intermediate/X_test_noncabg.csv', index=False)


    return


def scale(X_train, X_test, X_test_cabg=None, X_test_noncabg=None):

    # RobustScaler: centers on the median and scales by the IQR, so it isn't
    # thrown off by skewed labs (CRP, troponin, lactate, bilirubin, etc.) or
    # by outliers. Ignores NaNs when computing statistics, so it's safe to
    # run before imputation.
    scaler = RobustScaler()
    scaler.fit(X_train)

    X_train_scaled = pd.DataFrame(
        scaler.transform(X_train), columns=X_train.columns, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=X_test.columns, index=X_test.index
    )

    X_train_scaled.to_csv(ROOT + 'data/intermediate/X_train.csv', index=False)
    X_test_scaled.to_csv(ROOT + 'data/intermediate/X_test.csv', index=False)

    X_test_cabg_scaled = None
    if X_test_cabg is not None:
        X_test_cabg_scaled = pd.DataFrame(
            scaler.transform(X_test_cabg), columns=X_test_cabg.columns, index=X_test_cabg.index
        )
        X_test_cabg_scaled.to_csv(ROOT + 'data/intermediate/X_test_cabg.csv', index=False)

    X_test_noncabg_scaled = None
    if X_test_noncabg is not None:
        X_test_noncabg_scaled = pd.DataFrame(
            scaler.transform(X_test_noncabg), columns=X_test_noncabg.columns, index=X_test_noncabg.index
        )
        X_test_noncabg_scaled.to_csv(ROOT + 'data/intermediate/X_test_noncabg.csv', index=False)

    return X_train_scaled, X_test_scaled, X_test_cabg_scaled, X_test_noncabg_scaled


def oversample():

    # set random state based on config file
    random_state = config['random_state']

    # load data
    X_train = pd.read_csv(ROOT + 'data/intermediate/X_train_imputed.csv')
    y_train = pd.read_csv(ROOT + 'data/intermediate/y_train.csv')

    # create smote model and apply it
    smote = SMOTE(random_state=random_state)

    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

    # export training data
    X_train_smote.to_csv(ROOT + 'data/intermediate/X_train_smote.csv', index=False)
    y_train_smote.to_csv(ROOT + 'data/intermediate/y_train_smote.csv', index=False)

    return



if __name__=="__main__":
    main()