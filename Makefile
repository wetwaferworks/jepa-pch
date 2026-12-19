# JEPA-PCH ... pure C17, standard library + libm only.
CC      ?= cc
CFLAGS  ?= -std=c17 -O2 -Wall -Wextra
LDFLAGS ?=
LDLIBS  ?= -lm

SRC_DIR := src
OBJ_DIR := build
BIN     := jepa_pch
TESTBIN := build/test_jepa
TESTBIN2 := build/test_jepa_g2
TESTBIN3 := build/test_jepa_g21
TESTBIN4 := build/test_jepa_g22
TESTBIN5 := build/test_jepa_g3

CORE_SRC := $(filter-out $(SRC_DIR)/main.c,$(wildcard $(SRC_DIR)/*.c))
CORE_OBJ := $(patsubst $(SRC_DIR)/%.c,$(OBJ_DIR)/%.o,$(CORE_SRC))
MAIN_OBJ := $(OBJ_DIR)/main.o
TEST_SRC := $(wildcard tests/*.c)
TEST_OBJ := $(patsubst tests/%.c,$(OBJ_DIR)/test_%.o,$(TEST_SRC))
G1_OBJ := $(OBJ_DIR)/test_test_g1.o
G2_OBJ := $(OBJ_DIR)/test_test_g2.o
G21_OBJ := $(OBJ_DIR)/test_test_g21.o
G22_OBJ := $(OBJ_DIR)/test_test_g22.o
G3_OBJ := $(OBJ_DIR)/test_test_g3.o

B1BIN   := build/b1_smoke

.PHONY: all test smoke b1smoke clean

all: $(BIN)

$(BIN): $(CORE_OBJ) $(MAIN_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LDLIBS)

$(OBJ_DIR)/%.o: $(SRC_DIR)/%.c
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -c -o $@ $<

$(OBJ_DIR)/test_%.o: tests/%.c
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -I$(SRC_DIR) -c -o $@ $<

$(TESTBIN): $(CORE_OBJ) $(G1_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LDLIBS)

$(TESTBIN2): $(CORE_OBJ) $(G2_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LDLIBS)

$(TESTBIN3): $(CORE_OBJ) $(G21_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LDLIBS)

$(TESTBIN4): $(CORE_OBJ) $(G22_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LDLIBS)

$(TESTBIN5): $(CORE_OBJ) $(G3_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LDLIBS)

test: $(TESTBIN) $(TESTBIN2) $(TESTBIN3) $(TESTBIN4) $(TESTBIN5)
	./$(TESTBIN)
	./$(TESTBIN2)
	./$(TESTBIN3)
	./$(TESTBIN4)
	./$(TESTBIN5)

# B0/B1 learning smoke (stretch item of the G1 gate; the bounded
# predecessor of the G2 trainer in src/train.c). Lives in tools/
# so it is not linked into the test binary.
$(OBJ_DIR)/tool_%.o: tools/%.c
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -I$(SRC_DIR) -c -o $@ $<

$(B1BIN): $(CORE_OBJ) $(OBJ_DIR)/tool_b1_smoke.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LDLIBS)

b1smoke: $(B1BIN)
	./$(B1BIN) configs/smoke.conf

# One-command smoke: build, test, generate the smoke dataset and the
# retina visualization. Plumbing evidence only (brief section 11).
smoke: all test
	./$(BIN) dataset --config configs/smoke.conf --out data/manifests/smoke
	./$(BIN) visualize --config configs/smoke.conf --out results/smoke/retina

clean:
	rm -rf $(OBJ_DIR) $(BIN)
