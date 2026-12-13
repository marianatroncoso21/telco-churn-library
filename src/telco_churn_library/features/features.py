import pandas as pd

from telco_churn_library.base import BaseTransformer


class CategoryFlag(BaseTransformer):
    """Creates a 0/1 column: 1 if the value of the column is in the given list of values."""

    def __init__(self, column: str, values: list, new_column: str):
        self.column = column
        self.values = values
        self.new_column = new_column

    def fit(self, df: pd.DataFrame):
        pass

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        new_df = df.copy()
        is_in_values = new_df[self.column].isin(self.values)
        new_df[self.new_column] = is_in_values.astype(int)
        return new_df


class HasFamily(BaseTransformer):
    """Creates a 0/1 column: 1 if the customer has a partner or dependents."""

    def __init__(
        self,
        partner_column: str = "Partner",
        dependents_column: str = "Dependents",
        new_column: str = "has_family",
    ):
        self.partner_column = partner_column
        self.dependents_column = dependents_column
        self.new_column = new_column

    def fit(self, df: pd.DataFrame):
        pass

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        new_df = df.copy()
        has_partner = new_df[self.partner_column] == "Yes"
        has_dependents = new_df[self.dependents_column] == "Yes"
        has_family = has_partner | has_dependents
        new_df[self.new_column] = has_family.astype(int)
        return new_df


class NewCustomer(BaseTransformer):
    """Creates a 0/1 column: 1 if the customer has less than max_months with the company."""

    def __init__(
        self,
        column: str = "tenure",
        max_months: int = 12,
        new_column: str = "new_customer",
    ):
        self.column = column
        self.max_months = max_months
        self.new_column = new_column

    def fit(self, df: pd.DataFrame):
        pass

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        new_df = df.copy()
        is_new = new_df[self.column] < self.max_months
        new_df[self.new_column] = is_new.astype(int)
        return new_df


class ServiceCounter(BaseTransformer):
    """Creates a column with the number of services the customer has (columns equal to "Yes")."""

    def __init__(self, columns: list, new_column: str = "n_services"):
        self.columns = columns
        self.new_column = new_column

    def fit(self, df: pd.DataFrame):
        pass

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        new_df = df.copy()
        has_service = new_df[self.columns] == "Yes"
        new_df[self.new_column] = has_service.sum(axis=1)
        return new_df
