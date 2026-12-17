# JEPA-PCH ... pure C17, standard library + libm only.
CC      ?= cc
CFLAGS  ?= -std=c17 -O2 -Wall -Wextra
LDFLAGS ?=
LDLIBS  ?= -lm

SRC_DIR := src
OBJ_DIR := build
BIN     := jepa_pch
TESTBIN := build/test_jepa

CORE_SRC := $(filter-out $(SRC_DIR)/main.c,$(wildcard $(SRC_DIR)/*.c))
CORE_OBJ := $(patsubst $(SRC_DIR)/%.c,$(OBJ_DIR)/%.o,$(CORE_SRC))
MAIN_OBJ := $(OBJ_DIR)/main.o
TEST_SRC := $(wildcard tests/*.c)
TEST_OBJ := $(patsubst tests/%.c,$(OBJ_DIR)/test_%.o,$(TEST_SRC))

.PHONY: all test smoke clean

all: $(BIN)

$(BIN): $(CORE_OBJ) $(MAIN_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LDLIBS)

$(OBJ_DIR)/%.o: $(SRC_DIR)/%.c
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -c -o $@ $<

$(OBJ_DIR)/test_%.o: tests/%.c
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -I$(SRC_DIR) -c -o $@ $<

$(TESTBIN): $(CORE_OBJ) $(TEST_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LDLIBS)

test: $(TESTBIN)
	./$(TESTBIN)

# One-command smoke: build, test, generate the smoke dataset and the
# retina visualization. Plumbing evidence only (brief section 11).
smoke: all test
	./$(BIN) dataset --config configs/smoke.conf --out data/manifests/smoke
	./$(BIN) visualize --config configs/smoke.conf --out results/smoke/retina

clean:
	rm -rf $(OBJ_DIR) $(BIN)
