import socket
from threading import Thread
import json
import base64
import os
import struct

update_model = {}
running = True

def startCentralizedServer():
    class UpdateModel(Thread): 
 
        def __init__(self, connection, ip, port): 
            Thread.__init__(self) 
            self.connection = connection
            self.ip = ip 
            self.port = port 
            print('Request received from Client IP : '+ip+' with port no : '+str(port)+"\n") 
 
        def run(self): 
            try:
                header = self.connection.recv(4)
                if len(header) != 4:
                    return
                size = struct.unpack('!I', header)[0]
                if size > 100000000:
                    self.connection.sendall(b'Invalid model payload size')
                    return
                payload = bytearray()
                while len(payload) < size:
                    chunk = self.connection.recv(min(65536, size - len(payload)))
                    if not chunk:
                        return
                    payload.extend(chunk)

                data = json.loads(payload.decode())
                request_type = str(data.get("request"))
                station = str(data.get("station")).strip()
                model = data.get("model")

                if request_type == 'update_model' and station and model:
                    station = os.path.basename(station)
                    model = base64.b64decode(model)
                    print("Updating model of station = "+station)
                    update_model[station] = model
                    print("Model successfully updated")
                    print("Total updated models are : "+str(len(update_model))+"\n")
                    os.makedirs('received', exist_ok=True)
                    with open(os.path.join('received', station + '.hdf5'), 'wb') as file:
                        file.write(model)
                    response = 'Model updated to server successfully'
                else:
                    response = 'Invalid model update request'
                self.connection.sendall(response.encode())
            except Exception as error:
                print("Server request failed:", error)
            finally:
                self.connection.close()
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM) 
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1) 
    server.bind(('127.0.0.1', 2222))
    print("Centralized Server Started & waiting for incoming connections\n\n")
    while running:
        server.listen(4)
        (connection, (ip,port)) = server.accept()
        newthread = UpdateModel(connection, ip, port)
        newthread.start() 
    
def startServer():
    Thread(target=startCentralizedServer).start()

startServer()

