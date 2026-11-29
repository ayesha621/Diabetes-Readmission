
import pandas as pd

# Load dataset
df = pd.read_csv(
    'diabetic_data.csv',
    na_values=['?'],
    low_memory=False
)

# Generate data dictionary
data_dictionary = pd.DataFrame({
    'Feature Name': df.columns,

    'Type': [
        'Numerical' if pd.api.types.is_numeric_dtype(df[col])
        else 'Nominal'
        for col in df.columns
    ],

    'Description': [''] * len(df.columns),

    'Values': [
        ', '.join(map(str, df[col].dropna().unique()[:5]))
        for col in df.columns
    ],

    '% Missing': (df.isnull().mean() * 100).round(2).values
})

# Export to Excel
data_dictionary.to_excel(
    'Diabetes_Data_Dictionary.xlsx',
    index=False
)

pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)

print(data_dictionary.to_string(index=False))

print(data_dictionary)
print("\nData dictionary successfully generated!")
