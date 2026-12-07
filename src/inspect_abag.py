from pathlib import Path
import pandas as pd

file_path = Path(
    r"C:\Users\Harpa\Downloads\CP\data\raw\abag_rhna_progress_2015_2023.xlsx"
)

excel_file = pd.ExcelFile(file_path)

print("Sheets:")
print(excel_file.sheet_names)

for sheet in excel_file.sheet_names:
    df = pd.read_excel(
    file_path,
    sheet_name=sheet,
    header=None
)

print("Rows and columns:", df.shape)

print("\nFirst 25 rows:")
print(df.head(25).to_string(index=False, header=False))