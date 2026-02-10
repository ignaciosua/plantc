CC      = gcc
CFLAGS  = -Wall -O3 -std=c11 -march=native
LDFLAGS = -lraylib -lm -lpthread -ldl -lrt -lX11 -lGL
TARGET  = plant_sim

all: $(TARGET)
$(TARGET): plant_sim.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)
run: $(TARGET)
	./$(TARGET)
clean:
	rm -f $(TARGET)
