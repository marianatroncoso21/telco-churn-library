import pandas as pd

from telco_churn_library.features.features import (
    CategoryFlag,
    HasFamily,
    NewCustomer,
    ServiceCounter,
)


def test_category_flag_marks_values_in_list():
    df = pd.DataFrame({"Contract": ["Month-to-month", "One year", "Two year"]})
    flag = CategoryFlag(
        column="Contract",
        values=["One year", "Two year"],
        new_column="long_contract",
    )
    flag.fit(df)
    result = flag.transform(df)
    assert list(result["long_contract"]) == [0, 1, 1]


def test_has_family_partner_or_dependents():
    df = pd.DataFrame(
        {
            "Partner": ["Yes", "No", "Yes", "No"],
            "Dependents": ["No", "Yes", "Yes", "No"],
        }
    )
    has_family = HasFamily()
    has_family.fit(df)
    result = has_family.transform(df)
    assert list(result["has_family"]) == [1, 1, 1, 0]


def test_new_customer_less_than_max_months():
    df = pd.DataFrame({"tenure": [11, 12]})
    new_customer = NewCustomer()
    new_customer.fit(df)
    result = new_customer.transform(df)
    assert list(result["new_customer"]) == [1, 0]


def test_service_counter_counts_yes():
    df = pd.DataFrame(
        {
            "OnlineSecurity": ["Yes", "Yes", "No"],
            "StreamingTV": ["Yes", "No", "No internet service"],
        }
    )
    counter = ServiceCounter(columns=["OnlineSecurity", "StreamingTV"])
    counter.fit(df)
    result = counter.transform(df)
    assert list(result["n_services"]) == [2, 1, 0]


def test_category_flag_empty_dataframe():
    df = pd.DataFrame({"Contract": []})
    flag = CategoryFlag(
        column="Contract",
        values=["One year", "Two year"],
        new_column="long_contract",
    )
    flag.fit(df)
    result = flag.transform(df)
    assert "long_contract" in result.columns
    assert len(result) == 0


def test_has_family_empty_dataframe():
    df = pd.DataFrame({"Partner": [], "Dependents": []})
    has_family = HasFamily()
    has_family.fit(df)
    result = has_family.transform(df)
    assert "has_family" in result.columns
    assert len(result) == 0


def test_new_customer_empty_dataframe():
    df = pd.DataFrame({"tenure": []})
    new_customer = NewCustomer()
    new_customer.fit(df)
    result = new_customer.transform(df)
    assert "new_customer" in result.columns
    assert len(result) == 0


def test_service_counter_empty_dataframe():
    df = pd.DataFrame({"OnlineSecurity": [], "StreamingTV": []})
    counter = ServiceCounter(columns=["OnlineSecurity", "StreamingTV"])
    counter.fit(df)
    result = counter.transform(df)
    assert "n_services" in result.columns
    assert len(result) == 0
