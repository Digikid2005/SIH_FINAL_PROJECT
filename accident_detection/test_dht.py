import time
import adafruit_dht
import board

dht = adafruit_dht.DHT11(board.D17)

while True:
    try:
        t = dht.temperature
        h = dht.humidity
        print("Temp:", t, "°C  Hum:", h, "%")
    except Exception as e:
        print("Read error:", e)
    time.sleep(2)
