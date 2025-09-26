import socket
import time
import random
import threading
import pandas as pd


class SocketServer:
    def __init__(self, host="localhost", port=9999):
        self.host = host
        self.port = port
        self.socket = None
        self.running = False
        self.comentarios_muestra = pd.read_csv("./data/test_data.csv")["texto"].tolist()

    def start_server(self):
        """Inicia el servidor de socket"""
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.socket.bind((self.host, self.port))
        self.socket.listen(1)
        self.running = True

        print(f"Servidor escuchando en {self.host}:{self.port}")
        print("Esperando conexión de Spark Streaming...")

        while self.running:
            try:
                client, address = self.socket.accept()
                print(f"Conexión establecida desde {address}")

                # Manejar cliente en un hilo separado
                client_thread = threading.Thread(
                    target=self.handle_client, args=(client,)
                )
                client_thread.start()

            except Exception as e:
                if self.running:
                    print(f"Error en el servidor: {e}")

    def handle_client(self, client):
        """Envía comentarios al cliente conectado"""
        try:
            while self.running:
                comentario = random.choice(self.comentarios_muestra)

                mensaje = comentario + "\n"
                client.send(mensaje.encode("utf-8"))
                print(f"Enviado: {comentario[:50]}...")

                time.sleep(random.uniform(0.5, 2.0))

        except (BrokenPipeError, ConnectionResetError):
            print("Cliente desconectado")
        except Exception as e:
            print(f"Error al enviar datos: {e}")
        finally:
            client.close()

    def stop_server(self):
        """Detiene el servidor"""
        self.running = False
        if self.socket:
            self.socket.close()
        print("Servidor detenido")


if __name__ == "__main__":
    servidor = SocketServer()

    try:
        servidor.start_server()
    except KeyboardInterrupt:
        print("\nDeteniendo servidor...")
        servidor.stop_server()
