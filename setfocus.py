import os
import fcntl
import sys

bus = 7
address = 0x0C

focus = int(sys.argv[1])
focus = max(0, min(1000, focus))

value = int(focus / 1000.0 * 4095) << 4

fd = os.open("/dev/i2c-{}".format(bus), os.O_RDWR)

try:
    fcntl.ioctl(fd, 0x0703, address)

    # Initialisation du moteur
    os.write(fd, bytes([0x02, 0x00]))

    # Positionnement de la lentille
    os.write(fd, bytes([0x00, value >> 8]))
    os.write(fd, bytes([0x01, value & 0xFF]))

    print("Focus :", focus)
finally:
    os.close(fd)
