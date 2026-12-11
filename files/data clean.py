import pandas as pd
df1 = pd.read_csv('docs/Student_performance_data _.csv')
df2 = pd.read_excel('docs/Student_Performance_Warehouse_Data_combined.xlsx')
df = pd.concat([df1.dropna().drop_duplicates(), df2.dropna().drop_duplicates()], ignore_index=True)
df.to_csv('docs/integrated_dataset.csv', index=False)
print(df.shape)