# EP2-PLN# EP2-PLN

**Resumo**

Repositório criado para o *Exercício Prático 2* da disciplina *Introdução ao Processamento de Língua Natural (PLN)* — objetivo: construir classificadores ternario que avaliem se textos gerados pertencem ao setor desejado. Este repositório implementa a **Parte 1** do trabalho descrito nos slides, entregando infraestrutura de treino, experimentação (grid-search / cross-validation) e geração de previsões.

---

## Estrutura do repositório

```
EP1-PLN/
├─ src/
│  ├─ data/train                       # datasets de treino/teste
│  │  ├─ ep2_train.csv
│  │  
│  ├─ models/                       # modelos treinados (salvos automaticamente)
│  │  
│  ├─ results/      
│  │  └─ treino_base/                # logs & predições
│  │  ├─ treino_com_classw/
│  │  ├─ treino_com_under/
│  │  └─ treino_Pre/
│  ├─ treinoBase.py              
│  ├─ treinoClassw.py  
│  ├─ treinoPre.py  
│  ├─ treinoUnder.py  
│  └─ teste.py                     
                
```
---

## O que este repositório resolve (mapeamento com os slides)

Conforme o enunciado (PDF), a Parte 1 pede a construção de classificadores para 1 tarefas ternaria . Este repositório implementa:

- Pipeline TF-IDF + classif. tradicionais (MultinomialNB, LogisticRegression, RandomForest, AdaBoost, etc.).
- Pipeline Word2Vec custom `Word2VecVectorizer` (treina um W2V no `fit()` e transforma documentos em vetores por média, opcionalmente ponderada por TF-IDF).
- Realização de grid-search manual com `ParameterGrid` + KFold (validação cruzada) e log incremental dos resultados.
- 4 tipos diferentes de treino testando diferentes tecnicas:
    treinoPre.py: inclui pré-processamento textual integrado na pipeline.
    treinoClassw.py: aplica estratégias de class_weight para lidar com desbalanceamento de classes.
    treinoUnder.py: testa undersampling usando RandomUnderSampler.
    treinoBase.py: funciona como baseline sem alterações específicas para desbalanceamento.
- Script para gerar analises do modelo melhor usando eli5 (`src/teste.py`).

Essas etapas cobrem o esperado na Parte 1: preparar pipeline, treinar com validação cruzada e salvar resultados (acurácia média de 10 folds, logs e arquivos de predições).

---

## Dependências (instalar antes de rodar)

Recomendado criar um virtualenv e instalar as dependências:

```bash
python -m venv .venv
source .venv/bin/activate       # Linux / macOS
.\.venv\Scripts\activate      # Windows (PowerShell: .\.venv\Scripts\Activate.ps1)

pip install --upgrade pip
pip install -r requirements.txt
```

---

## Como rodar — Treinamento (Parte 1)

O script principal de treino é `src/treinoBase.py`. Ele já vem configurado, por padrão, para executar sobre o dataset de treino. Todos podem ser iniciados da mesma forma

1. Para treinar a tarefa (padrão):

```bash
python src/treinoBase.py <atividade>
```
---

## Como rodar — Teste / Geração de predições

O script `src/teste.py` foi criado para gerar estatisticas de analise com base no melhor modelo descrito no relatorio.

Por padrão, `src/teste.py` usa as constantes no topo do arquivo (ajuste conforme necessário):


Para executar:

```bash
python src/teste.py
```

Saída:
- Diretorio `analysis_outputs` 

---

