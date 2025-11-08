import pandas as pd

# Lê o CSV original
atividade = 'complexo_simples'
df = pd.read_csv(f"src/results/{atividade}/predictions_output_{atividade}.csv")

# Isola apenas a coluna 'predicted_style'
coluna = df[['predicted_style']]

# Salva em um novo arquivo CSV
coluna.to_csv(f"src/results/{atividade}/predicted_style_{atividade}.csv", index=False)
