from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, regexp_replace, lower, trim
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    HashingTF,
    IDF,
    StopWordsRemover,
    RegexTokenizer,
)
from pyspark.ml.classification import NaiveBayes
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os


class SentimentAnalyzer:
    def __init__(self):
        self.spark = SparkSession.builder.appName("analisis_sentimientos").getOrCreate()

        self.pipeline = None
        self.model = None
        self.num_features = 10000

    def prepare_dataset(self):
        """Preparar conjunto de datos"""
        dataframe = self.spark.read.option("header", True).csv(
            f"file:///root/big_data/sentiment_analysis/data/dataset_sentimientos_500.csv"
        )

        def map_sentiment_batch(df):
            return df.withColumn(
                "num_etiqueta",
                when(col("etiqueta") == "negativo", 0)
                .when(col("etiqueta") == "positivo", 1)
                .otherwise(2),
            )

        dataframe = map_sentiment_batch(dataframe)
        return dataframe

    def create_pipeline(self):
        """Crea el pipeline de procesamiento y clasificación"""
        # Tokenizador con regex
        regex_tokenizer = RegexTokenizer(
            inputCol="texto_limpio", outputCol="palabras", pattern="\\W"
        )

        # Remover stopwords
        stopwords_remover = StopWordsRemover(
            inputCol="palabras", outputCol="palabras_filtradas"
        )

        # HashingTF para vectorización
        hashing_tf = HashingTF(
            inputCol="palabras_filtradas",
            outputCol="features_tf",
            numFeatures=self.num_features,
        )

        # IDF para ponderación mayor de palabras distintivas
        idf = IDF(inputCol="features_tf", outputCol="features")

        # Clasificador Naive Bayes
        naive_bayes = NaiveBayes(
            featuresCol="features",
            labelCol="num_etiqueta",
            predictionCol="prediction",
            probabilityCol="probability",
            smoothing=1.0,
        )

        pipeline = Pipeline(
            stages=[regex_tokenizer, stopwords_remover, hashing_tf, idf, naive_bayes]
        )

        return pipeline

    def clean_text(self, df):
        """Limpia el texto usando expresiones regulares"""
        lower_text = lower(col("texto"))
        without_urls = regexp_replace(lower_text, r"https?://\S+|www\.\S+", "")
        without_mentions = regexp_replace(without_urls, r"@\w+", "")
        without_hashtags = regexp_replace(without_mentions, r"#\w+", "")
        without_punctuation = regexp_replace(without_hashtags, r"[^\w\s]", " ")
        single_spaced = regexp_replace(without_punctuation, r"\s+", " ")

        return df.withColumn("texto_limpio", trim(single_spaced))

    def train_model(self):
        """Entrena el modelo"""
        print("Preparando datos de entrenamiento...")
        data = self.prepare_dataset()
        data = self.clean_text(data)

        train_data, test_data = data.randomSplit([0.8, 0.2], seed=42)

        print(f"Datos de entrenamiento: {train_data.count()} registros")
        print(f"Datos de prueba: {test_data.count()} registros")

        print("Creando pipeline de ML...")
        self.pipeline = self.create_pipeline()

        print("Entrenando modelo...")
        self.model = self.pipeline.fit(train_data)

        print("Modelo entrenado exitosamente!")

        self.show_detailed_metrics(train_data, test_data)

        return self.model

    def show_detailed_metrics(self, train_data, test_data):
        """Muestra métricas detalladas del modelo"""

        evaluator = MulticlassClassificationEvaluator(
            labelCol="num_etiqueta", predictionCol="prediction", metricName="accuracy"
        )

        train_predictions = self.model.transform(train_data)
        train_accuracy = evaluator.evaluate(train_predictions)
        print(f"Accuracy en datos de entrenamiento: {train_accuracy:.2%}")

        test_predictions = self.model.transform(test_data)
        test_accuracy = evaluator.evaluate(test_predictions)
        print(f"Accuracy en datos de prueba: {test_accuracy:.2%}")

        evaluator_precision = MulticlassClassificationEvaluator(
            labelCol="num_etiqueta",
            predictionCol="prediction",
            metricName="weightedPrecision",
        )
        evaluator_recall = MulticlassClassificationEvaluator(
            labelCol="num_etiqueta",
            predictionCol="prediction",
            metricName="weightedRecall",
        )
        evaluator_f1 = MulticlassClassificationEvaluator(
            labelCol="num_etiqueta", predictionCol="prediction", metricName="f1"
        )

        train_precision = evaluator_precision.evaluate(train_predictions)
        train_recall = evaluator_recall.evaluate(train_predictions)
        train_f1 = evaluator_f1.evaluate(train_predictions)

        test_precision = evaluator_precision.evaluate(test_predictions)
        test_recall = evaluator_recall.evaluate(test_predictions)
        test_f1 = evaluator_f1.evaluate(test_predictions)

        # Crear dataframe con metricas
        metrics_data = [
            (
                "Conjunto de Entrenamiento",
                train_accuracy,
                train_precision,
                train_recall,
                train_f1,
            ),
            ("Conjunto de Prueba", test_accuracy, test_precision, test_recall, test_f1),
        ]
        metrics_df = self.spark.createDataFrame(
            metrics_data,
            ["Conjunto", "Accuracy", "Precision", "Recall", "F1-Score"],
        )

        # Guardar métricas en CSV
        results_dir = "/root/big_data/sentiment_analysis/results"
        if not os.path.exists(results_dir):
            os.makedirs(results_dir)

        metrics_df.toPandas().to_csv(f"{results_dir}/model_metrics.csv", index=False)

        plt.figure(figsize=(8, 6))
        sns.set_style("whitegrid")
        metrics_plot_df = metrics_df.toPandas().melt(
            id_vars=["Conjunto"],
            value_vars=["Accuracy", "Precision", "Recall", "F1-Score"],
            var_name="Métrica",
            value_name="Valor",
        )
        bars = sns.barplot(
            data=metrics_plot_df, x="Métrica", y="Valor", hue="Conjunto", palette="muted"
        )
        for bar in bars.patches:
            height = bar.get_height()
            bars.annotate(
                f"{height:.2%}",
                (bar.get_x() + bar.get_width() / 2, height),
                ha="center",
                va="bottom",
                fontsize=10,
                color="black",
                xytext=(0, 5),
                textcoords="offset points",
            )
        plt.ylim(0, 1.5)
        plt.title("Métricas del Modelo de Análisis de Sentimientos", fontsize=16, pad=20)
        plt.ylabel("Valor", fontsize=14)
        plt.xlabel("Métrica", fontsize=14)
        plt.legend(title="Conjunto", fontsize=12, title_fontsize=12)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(f"{results_dir}/model_metrics.png", dpi=300)

        self.create_confusion_matrix(test_predictions)

    def create_confusion_matrix(self, predictions):
        """Crea la matriz de confusión"""
        print(f"\n{'='*20} MATRIZ DE CONFUSIÓN {'='*20}")

        confusion_data = (
            predictions.groupBy("num_etiqueta", "prediction").count().collect()
        )

        matrix = np.zeros((3, 3), dtype=int)
        labels_map = {0: "negativo", 1: "positivo", 2: "neutral"}

        for row in confusion_data:
            actual = int(row["num_etiqueta"])
            predicted = int(row["prediction"])
            count = row["count"]
            matrix[actual][predicted] = count

            actual_label = labels_map[actual]
            predicted_label = labels_map[predicted]
            print(
                f"Actual: {actual_label:8} | Predicho: {predicted_label:8} | Cantidad: {count:3}"
            )

        self.plot_confusion_matrix(matrix, labels_map)

        return matrix

    def plot_confusion_matrix(self, matrix, labels_map):
        """Genera y guarda la imagen de la matriz de confusión"""
        plt.figure(figsize=(10, 8))

        sns.set_style("whitegrid")
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=list(labels_map.values()),
            yticklabels=list(labels_map.values()),
            cbar_kws={"label": "Cantidad de predicciones"},
        )

        plt.title("Matriz de Confusión - Análisis de Sentimientos", fontsize=16, pad=20)
        plt.xlabel("Predicción", fontsize=14)
        plt.ylabel("Etiqueta Real", fontsize=14)

        results_dir = "/root/big_data/sentiment_analysis/results"
        if not os.path.exists(results_dir):
            os.makedirs(results_dir)

        filename = f"{results_dir}/confusion_matrix.png"
        plt.savefig(filename, dpi=300, bbox_inches="tight")

    def process_stream(self, host="localhost", port=9999):
        """Procesa el stream usando Structured Streaming"""
        print(f"Conectando a {host}:{port}")

        try:
            lines = (
                self.spark.readStream.format("socket")
                .option("host", host)
                .option("port", port)
                .load()
            )

            comments = lines.select(col("value").alias("texto"))
            clean_comments = self.clean_text(comments)

            if self.model:
                predictions = self.model.transform(clean_comments)

                sentiment_results = predictions.withColumn(
                    "sentimiento",
                    when(col("prediction") == 0, "negativo")
                    .when(col("prediction") == 1, "positivo")
                    .otherwise("neutral"),
                )

                def process_batch(dataframe, epoch_id):
                    print(f"\n========== Batch {epoch_id} ==========")

                    if dataframe.count() > 0:
                        results = dataframe.select(
                            "texto", "sentimiento", "prediction"
                        ).collect()

                        for row in results:
                            original_text = row["texto"][:100]
                            sentiment = row["sentimiento"]

                            print(f"\nComentario: {original_text}")
                            print(f"Sentimiento: {sentiment}")
                            print("-" * 50)

                        # Estadísticas del batch
                        total = len(results)
                        positives = len(
                            [item for item in results if item["prediction"] == 1]
                        )
                        negatives = len(
                            [item for item in results if item["prediction"] == 0]
                        )
                        neutrals = len(
                            [item for item in results if item["prediction"] == 2]
                        )

                        print(f"\nResumen del batch:")
                        print(f"\nTotal comentarios: {total}")
                        if total > 0:
                            print(
                                f"\nPositivos: {positives} ({(positives / total) * 100:.1f}%)"
                            )
                            print(
                                f"\nNegativos: {negatives} ({(negatives / total) * 100:.1f}%)"
                            )
                            print(
                                f"\nNeutrales: {neutrals} ({(neutrals / total) * 100:.1f}%)"
                            )
                    else:
                        print("No hay comentarios en este batch")

                # Configurar el streaming query
                query = (
                    sentiment_results.writeStream.foreachBatch(process_batch)
                    .outputMode("append")
                    .trigger(processingTime="5 seconds")
                    .start()
                )

            else:
                print("Modelo no disponible")
                # Solo mostrar texto sin predicciones
                query = (
                    clean_comments.writeStream.format("console")
                    .outputMode("append")
                    .trigger(processingTime="5 seconds")
                    .start()
                )

            print("\nIniciando análisis de sentimientos en tiempo real...")
            print("Esperando comentarios...")

            query.awaitTermination()

        except Exception as e:
            print(f"Error en streaming: {e}")
            self.stop_streaming()

    def stop_streaming(self):
        """Detiene el streaming de manera segura"""
        try:
            # Detener todas las queries activas
            for stream in self.spark.streams.active:
                stream.stop()

            print("Streaming queries detenidas")
            self.spark.stop()
            print("SparkSession cerrada")
        except Exception as e:
            print(f"Error deteniendo streaming: {e}")


def main():
    print("=" * 60)
    print("SISTEMA DE ANÁLISIS DE SENTIMIENTOS EN TIEMPO REAL")
    print("=" * 60)

    analyzer = None

    try:
        analyzer = SentimentAnalyzer()
        analyzer.train_model()

        print("\n" + "=" * 60)
        print("INICIANDO PROCESAMIENTO DE STREAM")
        print("=" * 60)
        analyzer.process_stream(host="localhost", port=9999)

    except KeyboardInterrupt:
        print("\n\nDeteniendo análisis...")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        if analyzer:
            analyzer.stop_streaming()


if __name__ == "__main__":
    main()
