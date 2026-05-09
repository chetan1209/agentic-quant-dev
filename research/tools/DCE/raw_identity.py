import pandas as pd



class RawIdentityHandler:
    def __init__(self, df, feature_name, source_column, dtype_cast=None, fillna_value=None):
        self.df = df
        self.feature_name = feature_name
        self.source_column = source_column
        self.dtype_cast = dtype_cast
        self.fillna_value = fillna_value

    def validate_params(self):
        if not isinstance(self.source_column, str) or self.source_column not in self.df.columns:
            return False
        if not isinstance(self.feature_name, str) or not self.feature_name.strip():
            return False
        return True

    def compute_identity(self):
        result = self.df[self.source_column].copy()

        if self.fillna_value is not None:
            result = result.fillna(self.fillna_value)

        if self.dtype_cast is not None:
            result = result.astype(self.dtype_cast)

        self.df[self.feature_name] = result

    def compute(self):
        if not self.validate_params():
            raise ValueError("Invalid parameters for RawIdentityHandler")

        self.compute_identity()
        return self.df

    def validate_output(self):
        expected = self.df[self.source_column].copy()

        if self.fillna_value is not None:
            expected = expected.fillna(self.fillna_value)

        if self.dtype_cast is not None:
            expected = expected.astype(self.dtype_cast)

        return expected.equals(self.df[self.feature_name])