import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split, KFold, ParameterGrid
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score, confusion_matrix
from sklearn.base import clone, TransformerMixin, BaseEstimator
import joblib
import datetime
import warnings
import numpy as np
from pathlib import Path
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.model_selection import StratifiedKFold, ParameterGrid
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from sklearn.base import ClassifierMixin
from sklearn.preprocessing import FunctionTransformer
from sklearn.utils.validation import check_is_fitted
from collections import Counter

warnings.filterwarnings("ignore")  # Ignorar warnings de UndefinedMetricWarning, etc.

# if len(sys.argv) < 2:
#     print("Erro: Forneça o nome da atividade como um argumento.")
#     print("Exemplo de uso: python src/treino3.py arcaico_moderno")
#     sys.exit(1)

# atividade = sys.argv[1]
print(f"🚀 Iniciando treino para a atividade: {"ep2"}")

# Arquivo CSV de treino
TRAIN_CSV = f"src/data/train/ep2-train.csv"

# Diretórios de saída
MODEL_DIR = f"src/models"
RESULTS_DIR = f"src/results"

# Arquivos de log (serão gravados dentro de RESULTS_DIR)
LOG_FILE_ALL_RESULTS = os.path.join(RESULTS_DIR, "training_results_ep2.txt")
LOG_FILE_BEST_MODELS = os.path.join(RESULTS_DIR, "best_models_summary_ep2.txt")

# Certificar que diretórios existem
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# -------------------------
# Word2Vec transformer
# -------------------------
try:
    from gensim.models import Word2Vec
    from gensim.utils import simple_preprocess
except Exception as e:
    raise ImportError(
        "gensim não encontrado. Instale com: pip install gensim\n"
        "O pipeline Word2Vec depende do gensim."
    )

from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np
from gensim.models import Word2Vec
from gensim.utils import simple_preprocess
from sklearn.feature_extraction.text import TfidfVectorizer

class Word2VecVectorizer(BaseEstimator, TransformerMixin):
    """
    Transformer sklearn-compatible que treina um Word2Vec no fit()
    e transforma documentos em vetores pela média (ou média ponderada por TF-IDF).
    Importante: o __init__ NÃO deve modificar argumentos (ex.: não fazer `or {}`).
    """

    def __init__(self, vector_size=100, window=5, min_count=1, workers=4, sg=1,
                 seed=42, use_tfidf_weighting=False, tfidf_params=None):
        # Apenas armazenar os parâmetros exatamente como recebidos.
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.workers = workers
        self.sg = sg
        self.seed = seed
        self.use_tfidf_weighting = use_tfidf_weighting
        self.tfidf_params = tfidf_params  # NÃO substituir None por {} aqui

        # atributos preenchidos durante fit()
        self.w2v_model = None
        self.tfidf_vectorizer = None
        self._index_to_token = None

    def _tokenize(self, doc):
        if doc is None:
            return []
        return simple_preprocess(str(doc), deacc=True)

    def fit(self, X, y=None):
        # Normalizar tfidf_params aqui, não no __init__
        tfidf_params_local = {} if self.tfidf_params is None else dict(self.tfidf_params)

        # Tokenizar documentos e treinar Word2Vec
        tokenized = [self._tokenize(d) for d in X]
        self.w2v_model = Word2Vec(
            sentences=tokenized,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            workers=self.workers,
            sg=self.sg,
            seed=self.seed,
        )

        # Se usar ponderação por TF-IDF, ajustar um TfidfVectorizer nos textos do fit
        if self.use_tfidf_weighting:
            # garantir parâmetros razoáveis por padrão
            tfidf_default = {"analyzer": "word", "token_pattern": r"(?u)\b\w+\b"}
            tfidf_default.update(tfidf_params_local)
            self.tfidf_vectorizer = TfidfVectorizer(**tfidf_default)
            self.tfidf_vectorizer.fit(X)
            # criar mapa índice -> token para uso posterior
            inv_vocab = {v: k for k, v in self.tfidf_vectorizer.vocabulary_.items()}
            self._index_to_token = inv_vocab
        else:
            self.tfidf_vectorizer = None
            self._index_to_token = None

        return self

    def transform(self, X):
        # garante que o modelo foi treinado
        if self.w2v_model is None:
            raise RuntimeError("Word2VecVectorizer não foi fit() antes do transform()")

        out = np.zeros((len(X), self.vector_size), dtype=float)

        for i, doc in enumerate(X):
            if self.use_tfidf_weighting and self.tfidf_vectorizer is not None:
                tfidf_vec = self.tfidf_vectorizer.transform([doc])
                if tfidf_vec.nnz == 0:
                    out[i] = np.zeros(self.vector_size)
                    continue
                indices = tfidf_vec.indices
                data = tfidf_vec.data
                vec = np.zeros(self.vector_size, dtype=float)
                weight_sum = 0.0
                for idx, w in zip(indices, data):
                    token = self._index_to_token.get(idx)
                    if token is None:
                        continue
                    if token in self.w2v_model.wv:
                        vec += w * self.w2v_model.wv[token]
                        weight_sum += w
                if weight_sum > 0:
                    out[i] = vec / weight_sum
                else:
                    out[i] = np.zeros(self.vector_size)
            else:
                tokens = self._tokenize(doc)
                vec = np.zeros(self.vector_size, dtype=float)
                count = 0
                for t in tokens:
                    if t in self.w2v_model.wv:
                        vec += self.w2v_model.wv[t]
                        count += 1
                if count > 0:
                    out[i] = vec / count
                else:
                    out[i] = np.zeros(self.vector_size)
        return out

# -------------------------
# Imports adicionais necessários (se ainda não estiverem)
# -------------------------
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import LabelEncoder
from sklearn.base import ClassifierMixin
from sklearn.preprocessing import FunctionTransformer
from sklearn.utils.validation import check_is_fitted

# -------------------------
# Keras MLP sklearn-compatível com EarlyStopping
# -------------------------
class KerasMLPClassifier(BaseEstimator, ClassifierMixin):
    """
    Estimator sklearn-style que constrói uma MLP Keras no primeiro fit()
    e usa EarlyStopping para evitar overfitting.
    Aceita X denso (numpy array). Compatível com ImbPipeline.
    Parâmetros expostos com prefix clf__ na grid.
    """
    def __init__(
        self,
        units=128,
        dropout=0.5,
        lr=1e-3,
        epochs=20,
        batch_size=32,
        verbose=0,
        random_state=42,
        validation_split=0.1,
        early_stopping=True,
        patience=3,
        monitor="val_loss",
        min_delta=0.0,
        restore_best_weights=True,
    ):
        self.units = units
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.verbose = verbose
        self.random_state = random_state

        # early stopping params
        self.validation_split = validation_split
        self.early_stopping = early_stopping
        self.patience = patience
        self.monitor = monitor
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights

        # atributos criados no fit
        self.model_ = None
        self.n_classes_ = None
        self.input_dim_ = None
        self.label_encoder_ = None
        self.classes_ = None

    def _build_model(self, input_dim, n_classes):
        tf.random.set_seed(self.random_state)
        model = Sequential()
        model.add(Input(shape=(input_dim,)))
        model.add(Dense(self.units, activation="relu"))
        model.add(Dropout(self.dropout))
        model.add(Dense(max(32, self.units // 2), activation="relu"))
        model.add(Dropout(max(0.1, self.dropout * 0.5)))

        if n_classes > 2:
            model.add(Dense(n_classes, activation="softmax"))
            loss = "sparse_categorical_crossentropy"
            metrics = ["accuracy"]
        else:
            model.add(Dense(1, activation="sigmoid"))
            loss = "binary_crossentropy"
            metrics = ["accuracy"]

        opt = Adam(learning_rate=self.lr)
        model.compile(optimizer=opt, loss=loss, metrics=metrics)
        return model

    def fit(self, X, y):
        # garantir numpy array
        X = np.asarray(X)
        y = np.asarray(y)

        # label-encode caso y seja string
        self.label_encoder_ = LabelEncoder()
        y_enc = self.label_encoder_.fit_transform(y)
        self.classes_ = self.label_encoder_.classes_
        self.n_classes_ = len(self.classes_)

        self.input_dim_ = X.shape[1]

        # build do modelo
        self.model_ = self._build_model(self.input_dim_, self.n_classes_)

        # Determinar validation_split seguro (evitar erro em folds pequenos)
        val_split = float(self.validation_split) if self.validation_split else 0.0
        if val_split > 0.0:
            n_val = int(np.floor(X.shape[0] * val_split))
            if n_val < 1:
                # se o fold for pequeno demais, desabilita validação interna
                val_split = 0.0

        callbacks = []
        if self.early_stopping and val_split > 0.0:
            callbacks.append(
                tf.keras.callbacks.EarlyStopping(
                    monitor=self.monitor,
                    patience=self.patience,
                    min_delta=self.min_delta,
                    restore_best_weights=self.restore_best_weights,
                    verbose=max(0, self.verbose - 0),
                )
            )

        # fit
        if val_split > 0.0:
            self.model_.fit(
                X, y_enc,
                epochs=self.epochs,
                batch_size=self.batch_size,
                verbose=self.verbose,
                shuffle=True,
                validation_split=val_split,
                callbacks=callbacks
            )
        else:
            # sem validação interna (quando fold pequeno)
            self.model_.fit(
                X, y_enc,
                epochs=self.epochs,
                batch_size=self.batch_size,
                verbose=self.verbose,
                shuffle=True,
                callbacks=callbacks
            )

        return self

    def predict_proba(self, X):
        check_is_fitted(self, "model_")
        X = np.asarray(X)
        if self.n_classes_ > 2:
            proba = self.model_.predict(X, batch_size=self.batch_size, verbose=0)
            return proba  # shape (n_samples, n_classes)
        else:
            p = self.model_.predict(X, batch_size=self.batch_size, verbose=0).ravel()
            # retornar shape (n_samples, 2)
            return np.vstack([1 - p, p]).T

    def predict(self, X):
        proba = self.predict_proba(X)
        if self.n_classes_ > 2:
            idx = np.argmax(proba, axis=1)
            return self.label_encoder_.inverse_transform(idx)
        else:
            preds = (proba[:, 1] >= 0.5).astype(int)
            return self.label_encoder_.inverse_transform(preds)

    def score(self, X, y):
        y_pred = self.predict(X)
        return accuracy_score(y, y_pred)

# -------------------------
# Carregar dados e limpeza
# -------------------------
data = pd.read_csv(TRAIN_CSV, sep=";", encoding='latin-1')
before = len(data)
data = data.dropna(subset=["req_text"])              # remove NaN em text
data = data[data["req_text"].str.strip() != ""]      # remove strings vazias ou só espaços
after = len(data)

print(f"Arquivo de treino: {TRAIN_CSV}")
print(f"Linhas removidas: {before - after}")
print(f"Total de linhas após limpeza: {after}")

X = data["req_text"]
y = data["profession"]

# Dividir os dados em treino e teste (para simular um conjunto de teste)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# -------------------------
# Pipelines base (TF-IDF) - mantidos
# -------------------------
pipeline_lr_tfidf = ImbPipeline([
    ("tfidf", TfidfVectorizer()),
    ("sampler", "passthrough"),
    ("clf", LogisticRegression(max_iter=2000, solver="liblinear")),
])

pipeline_rf_tfidf = ImbPipeline([
    ("tfidf", TfidfVectorizer()),
    ("sampler", "passthrough"),
    ("clf", RandomForestClassifier(random_state=42)),
])


pipeline_keras_tfidf = ImbPipeline([
    ("tfidf", TfidfVectorizer()),
    ("to_dense", FunctionTransformer(lambda x: x.toarray(), accept_sparse=True)),
    ("sampler", "passthrough"),
    ("clf", KerasMLPClassifier(verbose=0, validation_split=0.1, early_stopping=True, patience=3)),
])

pipeline_dummy_tfidf = ImbPipeline([
    ("tfidf", TfidfVectorizer()),
    ("sampler", "passthrough"),
    ("clf", DummyClassifier(strategy="most_frequent")),
])

# -------------------------
# ImbPipelines base (Word2Vec)
# -------------------------
# NOTE: MultinomialNB não entra aqui pois espera features não-negativas (contagens/probabilidades).
pipeline_lr_w2v = ImbPipeline([
    ("w2v", Word2VecVectorizer()),
    ("sampler", "passthrough"),
    ("clf", LogisticRegression(max_iter=2000, solver="liblinear")),
])

pipeline_rf_w2v = ImbPipeline([
    ("w2v", Word2VecVectorizer()),
    ("sampler", "passthrough"),
    ("clf", RandomForestClassifier(random_state=42)),
])

pipeline_keras_w2v = ImbPipeline([
    ("w2v", Word2VecVectorizer()),
    ("sampler", "passthrough"),
    ("clf", KerasMLPClassifier(verbose=0)),
])

pipeline_dummy_w2v = ImbPipeline([
    ("w2v", Word2VecVectorizer()),
    ("sampler", "passthrough"),
    ("clf", DummyClassifier(strategy="most_frequent")),
])

# -------------------------
# Parâmetros (TF-IDF) - seus originais com leve ajuste
# -------------------------

parameters_lr = {
    "tfidf__ngram_range": [(1, 2)],
    "tfidf__max_df": [0.85],
    "tfidf__min_df": [1, 5],
    "clf__C": [25, 100],
    "clf__penalty": ["l1", "l2"],
    "sampler": [RandomUnderSampler(random_state=42)],
}

parameters_rf = {
    "tfidf__ngram_range": [(1, 2)],
    "tfidf__max_df": [0.85],
    "tfidf__min_df": [1],
    "clf__n_estimators": [200,150],
    "clf__max_depth": [None],
    "clf__min_samples_leaf": [3],
    "sampler": [RandomUnderSampler(random_state=42)],
}

parameters_keras_tfidf = {
    "tfidf__ngram_range": [(1, 2)],
    "tfidf__max_df": [0.85],
    "tfidf__min_df": [1],
    # Keras hyperparams (prefix clf__)
    "clf__units": [256, 128],
    "clf__dropout": [0.3],
    "clf__lr": [1e-3],
    "clf__batch_size": [64],
    "clf__epochs": [50],
    "sampler": [RandomUnderSampler(random_state=42)],
}

parameters_dummy = {
    "tfidf__ngram_range": [(1, 2)],
    "tfidf__max_df": [1.0],
    "tfidf__min_df": [1],
    "sampler": [RandomUnderSampler(random_state=42)],
}

# -------------------------
# Parâmetros (Word2Vec) - keep small to control tempo
# -------------------------
parameters_lr_w2v = {
    "w2v__vector_size": [500],
    "w2v__window": [30],
    "w2v__min_count": [1,5],
    "w2v__sg": [1],
    "w2v__use_tfidf_weighting": [False],
    "clf__C": [25,100],
    "clf__penalty": ["l2"],
    "sampler": [RandomUnderSampler(random_state=42)],
}

parameters_rf_w2v = {
    "w2v__vector_size": [500],
    "w2v__window": [5],
    "w2v__min_count": [1],
    "w2v__sg": [1],
    "w2v__use_tfidf_weighting": [False, True],
    "clf__n_estimators": [200,150],
    "clf__min_samples_leaf": [3, 5],
    "sampler": [RandomUnderSampler(random_state=42)],
}

parameters_keras_w2v = {
    "w2v__vector_size": [500],
    "w2v__window": [10],
    "w2v__min_count": [1],
    "w2v__sg": [1],
    "w2v__use_tfidf_weighting": [False, True],
    # Keras params
    "clf__units": [256, 128],
    "clf__dropout": [0.5],
    "clf__lr": [1e-3],
    "clf__batch_size": [64],
    "clf__epochs": [50],
    "sampler": [RandomUnderSampler(random_state=42)],
}

parameters_dummy_w2v = {
    "w2v__vector_size": [500],
    "w2v__window": [5],
    "w2v__min_count": [1],
    "w2v__sg": [1],
    "w2v__use_tfidf_weighting": [False, True],
    "sampler": [RandomUnderSampler(random_state=42)],
}

# -------------------------
# Construir lista unificada de modelos a testar (duplica TF-IDF + Word2Vec)
# -------------------------
models_to_test = {
    # TF-IDF variants (mantidos)
    "Random Forest (TF-IDF)": (pipeline_rf_tfidf, parameters_rf),
    "DummyClassifier (TF-IDF)": (pipeline_dummy_tfidf, parameters_dummy),

    # Word2Vec variants (NOTE: MNB omitted aqui)
    "Random Forest (Word2Vec)": (pipeline_rf_w2v, parameters_rf_w2v),
    "DummyClassifier (Word2Vec)": (pipeline_dummy_w2v, parameters_dummy_w2v),

    "Logistic Regression (TF-IDF)": (pipeline_lr_tfidf, parameters_lr),
    "Logistic Regression (Word2Vec)": (pipeline_lr_w2v, parameters_lr_w2v),

    "Keras MLP (TF-IDF)": (pipeline_keras_tfidf, parameters_keras_tfidf),
    "Keras MLP (Word2Vec)": (pipeline_keras_w2v, parameters_keras_w2v),
}

# Limpar o arquivo de log principal anterior, se existir (opcional)
with open(LOG_FILE_ALL_RESULTS, "w", encoding="utf-8") as f:
    f.write("Início do Log de Treinamento de Modelos (Resultados Incrementais)\n\n")
    class_counts = y_train.value_counts()
    total_samples = len(y_train)
    f.write("Proporção de Classes no Conjunto de Treinamento:\n")
    for cls, count in class_counts.items():
        f.write(f"  {cls}: {count} ({count/total_samples:.2%})\n")
    f.write(f"Total de amostras de treinamento: {total_samples}\n\n")

# Limpar o arquivo de log de melhores modelos, se existir (opcional)
with open(LOG_FILE_BEST_MODELS, "w", encoding="utf-8") as f:
    f.write("Sumário das Melhores Arquiteturas por Modelo\n\n")

# -------------------------
# Loop principal de treino (grid manual com KFold)
# -------------------------
for model_name, (base_pipeline, param_grid) in models_to_test.items():
    print(f"\nIniciando testes para o modelo: {model_name}...")

    best_score_model = -1  # Para rastrear a melhor acurácia/f1 para este modelo
    best_params_model = None
    best_estimator_model = None

    kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    all_params_combinations = list(ParameterGrid(param_grid))
    for i, params in enumerate(all_params_combinations):
        print(f"  Testando combinação {i+1} de {len(all_params_combinations)} para {model_name} com parâmetros: {params}")

        # clone para não poluir o pipeline base
        current_pipeline = clone(base_pipeline).set_params(**params)
        sampler_in_params = params.get('sampler', current_pipeline.get_params().get('sampler', 'passthrough'))

        # print claro sobre a combinação atual
        print(f"    Sampler selecionado para esta combinação: {sampler_in_params}")

        fold_accuracies = []
        fold_f1_scores = []

        for fold, (train_index, val_index) in enumerate(kf.split(X_train, y_train), start=1):
            n_splits = kf.get_n_splits()
            print(f"    Processando Fold {fold}/{n_splits} para {model_name} - Combinação {i+1}...")
            X_train_fold, X_val_fold = X_train.iloc[train_index], X_train.iloc[val_index]
            y_train_fold, y_val_fold = y_train.iloc[train_index], y_train.iloc[val_index]

            print(f"       Contagem antes do sampler: {y_train_fold.value_counts().to_dict()}")

            # Treina no fold
            current_pipeline.fit(X_train_fold, y_train_fold)
            y_pred_val = current_pipeline.predict(X_val_fold)

            fold_accuracies.append(accuracy_score(y_val_fold, y_pred_val))
            fold_f1_scores.append(f1_score(y_val_fold, y_pred_val, average="weighted"))

        avg_accuracy_cv = float(np.mean(fold_accuracies))
        avg_f1_cv = float(np.mean(fold_f1_scores))

        # Avaliar no conjunto de teste (treinando com todo o X_train)
        current_pipeline.fit(X_train, y_train)
        y_pred_test = current_pipeline.predict(X_test)
        test_accuracy = accuracy_score(y_test, y_pred_test)
        test_f1_score = f1_score(y_test, y_pred_test, average="weighted")

        # Salvar resultados desta combinação no log principal
        with open(LOG_FILE_ALL_RESULTS, "a", encoding="utf-8") as f:
            f.write(f"\n\n{'='*50}\n")
            f.write(f"Modelo: {model_name} - Combinação de Parâmetros {i+1}\n")
            f.write(f"Data e Hora: {datetime.datetime.now()}\n")
            f.write(f"Parâmetros: {params}\n")
            f.write(f"Média Acurácia (Validação Cruzada): {avg_accuracy_cv:.4f}\n")
            f.write(f"Média F1-Score (Validação Cruzada): {avg_f1_cv:.4f}\n")
            f.write(f"Acurácia no Conjunto de Teste: {test_accuracy:.4f}\n")
            f.write(f"F1-Score (weighted) no Conjunto de Teste: {test_f1_score:.4f}\n")
            f.write(f"Relatório de Classificação no Conjunto de Teste:\n")
            f.write(classification_report(y_test, y_pred_test) + "\n")
            f.write("Matriz de Confusão no Conjunto de Teste:\n")
            cm = confusion_matrix(y_test, y_pred_test, labels=y.unique())
            f.write(str(cm) + "\n")
            f.write(f"Classes: {y.unique().tolist()}\n")
            f.write(f"\n\n{'='*50}\n")

        # Rastrear o melhor (por CV accuracy)
        if avg_accuracy_cv > best_score_model:
            best_score_model = avg_accuracy_cv
            best_params_model = params
            best_estimator_model = current_pipeline

    # Salvar melhor estimador (se houver)
    if best_estimator_model is not None:
        # nome do arquivo inclui indicação TF-IDF ou Word2Vec
        safe_name = model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
        model_filename = f"best_{safe_name}_model.pkl"
        model_path = os.path.join(MODEL_DIR, model_filename)
        joblib.dump(best_estimator_model, model_path)

        with open(LOG_FILE_ALL_RESULTS, "a", encoding="utf-8") as f:
            f.write(f"\n\n{'='*50}\n")
            f.write(f"Melhor Arquitetura para {model_name} salva em {model_path}\n")
            f.write(f"Melhores Parâmetros: {best_params_model}\n")
            f.write(f"Melhor Acurácia (Validação Cruzada): {best_score_model:.4f}\n")
            f.write(f"\n\n{'='*50}\n")

        with open(LOG_FILE_BEST_MODELS, "a", encoding="utf-8") as f:
            f.write(f"\n\n{'='*50}\n")
            f.write(f"Modelo: {model_name}\n")
            f.write(f"Melhores Parâmetros: {best_params_model}\n")
            f.write(f"Melhor Acurácia (Validação Cruzada): {best_score_model:.4f}\n")
            f.write(f"Caminho do Modelo Salvo: {model_path}\n")
            f.write(f"\n\n{'='*50}\n")

print(f"\nTodos os testes de parâmetros foram concluídos e os resultados detalhados foram salvos em: {LOG_FILE_ALL_RESULTS}")
print(f"Os melhores modelos para cada tipo de classificador foram salvos como arquivos .pkl em: {MODEL_DIR} e um sumário está em: {LOG_FILE_BEST_MODELS}")