"""
Aula 07 - Machine Learning com Big Data
Lab: Pipeline basico de classificacao usando Spark MLlib.

Como testar localmente antes de enviar a PR:
    pip install -r requirements.txt
    pytest -v
"""
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator


def build_feature_vector(df, feature_cols):
    """
    Monta a coluna unica de vetores "features" exigida pelo MLlib a partir
    das colunas listadas em `feature_cols`, preservando as colunas originais.
    """
    assembler = VectorAssembler(inputCols=list(feature_cols), outputCol="features")
    return assembler.transform(df)


def train_classifier(train_df, label_col="label"):
    """
    Treina uma Regressao Logistica sobre a coluna "features" com o rotulo em
    `label_col` e retorna o MODELO TREINADO (resultado do .fit).
    """
    lr = LogisticRegression(featuresCol="features", labelCol=label_col)
    return lr.fit(train_df)


def evaluate_accuracy(model, test_df, label_col="label"):
    """
    Gera previsoes do modelo sobre `test_df` e retorna a acuracia
    (MulticlassClassificationEvaluator, metricName="accuracy") como float.
    """
    predictions = model.transform(test_df)
    evaluator = MulticlassClassificationEvaluator(
        labelCol=label_col, predictionCol="prediction", metricName="accuracy"
    )
    return float(evaluator.evaluate(predictions))
