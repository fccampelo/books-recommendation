## Descrição

Sistema de recomendação de livros baseado em técnicas de Machine Learning, utilizando o dataset Book-Crossing. O projeto se alinha ao ODS 4 da ONU (Educação de Qualidade).

## Dataset

[Book-Crossing Dataset (Kaggle)](https://www.kaggle.com/datasets/arashnic/book-recommendation-dataset)


## Estrutura

```
books-recommendation/
├── data/               # Arquivos CSV do dataset (não versionados)
├── notebooks/
│   ├── 01_eda.ipynb              # Análise Exploratória dos Dados
│   ├── 02_data_preparation.ipynb # Limpeza e Preparação dos Dados
│   └── 03_model_poc.ipynb        # Prova de Conceito do Modelo
├── src/
│   └── utils.py        # Funções auxiliares compartilhadas
├── requirements.txt
└── README.md
```

## Instalação

```bash
pip install -r requirements.txt
```

## Execução

Execute os notebooks na ordem numérica dentro da pasta `notebooks/`.

## Tecnologias

| Biblioteca | Uso |
|---|---|
| pandas | Manipulação de dados |
| numpy | Operações numéricas |
| matplotlib / seaborn | Visualizações |
| scikit-learn | Pré-processamento e métricas |
| scikit-surprise | Filtragem colaborativa (SVD, KNN) |
| scipy | Matrizes esparsas |

## Etapas do Projeto

1. **Coleta de Dados** — Download e carregamento do dataset Book-Crossing
2. **EDA** — Análise exploratória: distribuição de avaliações, sparsidade, outliers
3. **Pré-processamento** — Tratamento de ausentes, filtragem, normalização
4. **Treinamento** — SVD e KNN com divisão treino/teste 80/20
5. **Avaliação** — RMSE, MAE e Precision@K
