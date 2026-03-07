


import pandas as pd

# Load JSONL into a DataFrame
def read_data(file_path:str, outfile:str=None, sample_size: int | None = None):
    df = pd.read_json(file_path, lines=True)

    # Visualize just the first few rows to check structure
    print(df.head())

    # Explode the nested 'ctxs' column to see each context as its own row
    df_expanded = df.explode('ctxs')
    df_final = pd.json_normalize(df_expanded['ctxs'])
    df_final['question'] = df_expanded['question'].values

    # Display as an interactive table
    print(df_final.head())
    if outfile:
        print(f'saving final result to {outfile}')
        if sample_size:
            print("I'm saving small sample")
            df_final.iloc[:sample_size,:].to_csv(outfile, index=False)
        else:
            df_final.to_csv(outfile, index=False)
