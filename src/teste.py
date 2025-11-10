# analyze_only_pkl.py
# Requisitos: joblib, eli5, scikit-learn, pandas, matplotlib, seaborn
# pip install joblib eli5 scikit-learn pandas matplotlib seaborn

import os
import joblib
import eli5
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression

# ---------- CONFIG ----------
MODEL_PKL = "src/models/best_logistic_regression_tf-idf_model.pkl"  # ajuste se necessário
UNLABELED_TEXTS_CSV = None  # opcional: caminho para CSV com coluna 'text' (sem rótulos)
OUT_DIR = "analysis_outputs"
TOP_K = 30   # top-k features por classe e palavras para protótipos
SYNTH_WORDS_PER_PROTOTYPE = 25
LOW_CONF_THRESHOLD = 0.15  # margem de confiança; quanto menor, mais "fronteira" (multiclasse)
os.makedirs(OUT_DIR, exist_ok=True)

# ---------- carregar pipeline ----------
if not os.path.exists(MODEL_PKL):
    raise FileNotFoundError(f"Arquivo .pkl não encontrado em: {MODEL_PKL}")

pipe = joblib.load(MODEL_PKL)
if not hasattr(pipe, "named_steps"):
    raise RuntimeError("O objeto carregado não parece ser um Pipeline nomeado do sklearn.")

# tentar obter vectorizer e classificador
if 'tfidf' in pipe.named_steps and 'clf' in pipe.named_steps:
    vec = pipe.named_steps['tfidf']
    clf = pipe.named_steps['clf']
else:
    # tenta achar por tipo
    vec = None; clf = None
    for name, step in pipe.named_steps.items():
        if hasattr(step, "get_feature_names_out") or step.__class__.__name__.lower().find("tfidf")!=-1:
            vec = step
        if isinstance(step, LogisticRegression) or step.__class__.__name__.lower().find("logistic")!=-1:
            clf = step
    if vec is None or clf is None:
        raise RuntimeError("Não foi possível localizar 'tfidf' e 'clf' no pipeline. O pipeline deve conter TfidfVectorizer e LogisticRegression.")

print("Pipeline carregado com sucesso.")
classes = list(clf.classes_)

# ---------- (i) Interpretação global ----------
print("Gerando interpretação global (pesos do modelo)...")
try:
    feature_names = vec.get_feature_names_out()
except:
    feature_names = vec.get_feature_names()

coef = clf.coef_
# lidar com binário ou multi-classe
def top_features_per_class(coef, feature_names, classes, k=TOP_K):
    results = []
    if coef.ndim == 1:
        coef = np.vstack([-coef, coef])
        classes = [f"class_{i}" for i in range(coef.shape[0])]
    for idx, cls in enumerate(classes):
        arr = coef[idx]
        top_pos_idx = np.argsort(arr)[-k:][::-1]
        top_neg_idx = np.argsort(arr)[:k]
        top_pos = [(feature_names[i], float(arr[i])) for i in top_pos_idx]
        top_neg = [(feature_names[i], float(arr[i])) for i in top_neg_idx]
        results.append({'class': cls, 'top_pos': top_pos, 'top_neg': top_neg})
    return results

topk = top_features_per_class(coef, feature_names, classes, k=TOP_K)

# salvar CSVs e plots
for r in topk:
    cls = r['class']
    df_pos = pd.DataFrame(r['top_pos'], columns=['feature','weight'])
    df_neg = pd.DataFrame(r['top_neg'], columns=['feature','weight'])
    df_pos.to_csv(os.path.join(OUT_DIR, f"top_positive_{cls}.csv"), index=False, encoding='utf-8')
    df_neg.to_csv(os.path.join(OUT_DIR, f"top_negative_{cls}.csv"), index=False, encoding='utf-8')
    # plots
    plt.figure(figsize=(8,6))
    plt.barh(df_pos['feature'].iloc[::-1], df_pos['weight'].iloc[::-1])
    plt.title(f"Top {TOP_K} features POSITIVAS - classe: {cls}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"top_pos_{cls}.png"))
    plt.close()
    plt.figure(figsize=(8,6))
    plt.barh(df_neg['feature'].iloc[::-1], df_neg['weight'].iloc[::-1])
    plt.title(f"Top {TOP_K} features NEGATIVAS - classe: {cls}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"top_neg_{cls}.png"))
    plt.close()

# HTML ELI5 global
html_global = eli5.format_as_html(eli5.explain_weights(clf, vec=vec, top=TOP_K))
open(os.path.join(OUT_DIR, "eli5_global_weights.html"), "w", encoding="utf-8").write(html_global)
print("Interpretação global salva em", OUT_DIR)

# ---------- (ii) Interpretação local ----------
print("Gerando interpretações locais...")

def explain_text_and_save(text, idx_name):
    # Algumas versões do eli5 aceitam show_feature_values; outras não.
    # Tentamos usar e fazemos fallback para garantir compatibilidade.
    try:
        exp = eli5.explain_prediction(clf, text, vec=vec, top=TOP_K, show_feature_values=True)
    except TypeError:
        # fallback: versão do eli5 sem show_feature_values
        exp = eli5.explain_prediction(clf, text, vec=vec, top=TOP_K)
    html = eli5.format_as_html(exp)
    fname = os.path.join(OUT_DIR, f"explain_text_{idx_name}.html")
    open(fname, "w", encoding="utf-8").write(html)
    return fname

# 2.a) se o usuário forneceu um CSV de textos não rotulados, explique alguns
unlabeled_df = None
if UNLABELED_TEXTS_CSV and os.path.exists(UNLABELED_TEXTS_CSV):
    unlabeled_df = pd.read_csv(UNLABELED_TEXTS_CSV)
    if 'text' not in unlabeled_df.columns:
        raise RuntimeError("CSV não possui coluna 'text'.")
    print("Explicando até 20 textos não rotulados do arquivo fornecido...")
    sample_texts = unlabeled_df['text'].astype(str).dropna().head(20).tolist()
    explanations = []
    for i, t in enumerate(sample_texts):
        pred = pipe.predict([t])[0]
        proba = pipe.predict_proba([t])[0].tolist()
        fname = explain_text_and_save(t, f"unlabeled_{i}_pred_{pred}")
        explanations.append({'idx': i, 'text': t, 'pred': pred, 'proba': proba, 'file': fname})
    pd.DataFrame(explanations).to_csv(os.path.join(OUT_DIR, "explain_unlabeled_summary.csv"), index=False, encoding='utf-8')
else:
    # 2.b) Sem textos: criar protótipos sintéticos por classe (concatena top palavras)
    print("Nenhum arquivo de textos fornecido — criando protótipos sintéticos por classe para explicação local.")
    protos = []
    for r in topk:
        cls = r['class']
        words = [w for w,_ in r['top_pos'][:SYNTH_WORDS_PER_PROTOTYPE]]
        proto_text = " ".join(words)
        pred = pipe.predict([proto_text])[0]
        proba = pipe.predict_proba([proto_text])[0].tolist()
        fname = explain_text_and_save(proto_text, f"proto_{cls}_pred_{pred}")
        protos.append({'class': cls, 'proto_text': proto_text, 'pred': pred, 'proba': proba, 'file': fname})
    pd.DataFrame(protos).to_csv(os.path.join(OUT_DIR, "synthetic_prototypes_summary.csv"), index=False, encoding='utf-8')
    print("Protótipos sintéticos e explicações salvos em:", OUT_DIR)

# ---------- (iii) Análise de erros: alternativas sem rótulos ----------
print("Análise de erros: sem rótulos vamos usar estratégias alternativas (incerteza, exemplos ambíguos sintéticos).")

# 3.a) Se houver textos não rotulados, selecionar amostras de baixa confiança
if UNLABELED_TEXTS_CSV and os.path.exists(UNLABELED_TEXTS_CSV):
    texts = unlabeled_df['text'].astype(str).dropna().tolist()
    probs = pipe.predict_proba(texts)
    # Para multiclasses, medimos "confiança" como a diferença entre top2 prob
    def top2_margin(p):
        s = np.sort(p)[::-1]
        if len(s) < 2: return s[0]
        return s[0] - s[1]
    margins = [top2_margin(p) for p in probs]
    df_unc = pd.DataFrame({'text': texts, 'pred': pipe.predict(texts), 'proba': list(probs), 'margin_top2': margins})
    # selecionar os N mais baixos (mais ambíguos)
    df_unc_sorted = df_unc.sort_values('margin_top2').head(200)
    df_unc_sorted.to_csv(os.path.join(OUT_DIR, "low_confidence_samples.csv"), index=False, encoding='utf-8')
    # gerar explicações para os top 20 mais ambíguos
    for i,row in df_unc_sorted.head(20).iterrows():
        explain_text_and_save(row['text'], f"lowconf_{i}_pred_{row['pred']}")
    print("Low-confidence samples salvos e explicados.")
else:
    # 3.b) Criar exemplos ambíguos sintéticos: mistura de palavras positivas de classe A com palavras negativas de classe B
    print("Gerando exemplos ambíguos sintéticos (mistura de palavras pró/contra classes) para inspeção manual.")
    synthetic_ambiguous = []
    if len(topk) >= 2:
        for i in range(len(topk)):
            for j in range(len(topk)):
                if i == j: continue
                class_i = topk[i]['class']; class_j = topk[j]['class']
                words_i = [w for w,_ in topk[i]['top_pos'][:SYNTH_WORDS_PER_PROTOTYPE//2]]
                words_j_neg = [w for w,_ in topk[j]['top_neg'][:SYNTH_WORDS_PER_PROTOTYPE//2]]
                # construir texto ambíguo
                text = " ".join(words_i[:SYNTH_WORDS_PER_PROTOTYPE//2] + words_j_neg[:SYNTH_WORDS_PER_PROTOTYPE//2])
                pred = pipe.predict([text])[0]
                proba = pipe.predict_proba([text])[0].tolist()
                fname = explain_text_and_save(text, f"ambig_{class_i}_vs_{class_j}_pred_{pred}")
                synthetic_ambiguous.append({'class_i': class_i, 'class_j': class_j, 'text': text, 'pred': pred, 'proba': proba, 'file': fname})
    pd.DataFrame(synthetic_ambiguous).to_csv(os.path.join(OUT_DIR, "synthetic_ambiguous_samples.csv"), index=False, encoding='utf-8')
    print("Exemplos ambíguos sintéticos gerados e explicados.")

# 3.c) Preparar arquivo para rotular manualmente (se quiser fazer análise de erros real depois)
# Se o usuário tiver textos não rotulados: já geramos low_confidence_samples.csv
# Caso contrário: use synthetic_ambiguous_samples.csv ou synthetic_prototypes_summary.csv
print("\n=== PASSO SEGUINTE PARA ANÁLISE DE ERROS REAL ===")
print("Para fazer a análise de erros quantitativa (matriz de confusão, métricas), você precisa")
print("de um CSV rotulado com colunas: 'text' e 'label'.")
print("Escolha um dos arquivos gerados em 'analysis_outputs/' para rotular manualmente:")
print(" - low_confidence_samples.csv  (se você forneceu textos não rotulados)")
print(" - synthetic_ambiguous_samples.csv  (exemplos sintéticos difíceis)")
print(" - synthetic_prototypes_summary.csv (protótipos por classe)")
print("Após rotular, coloque o CSV (colunas 'text','label') como 'analysis_outputs/labeled_for_error_analysis.csv'")
print("e execute a análise de erros real (confusion matrix, classification report).")
print("Se quiser, eu te forneço o comando/versão do script para rodar essa análise quando você retornar o CSV rotulado.")
print("\nFIM. Outputs em:", OUT_DIR)
