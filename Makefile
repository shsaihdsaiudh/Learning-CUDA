# *********************************************************************
# Learning-CUDA Makefile
# Targets:
#   make               		: Build + run tests (default, non-verbose)
#   make build         		: Only compile (no run)
#   make run           		: Run tests (after build, non-verbose)
#   make run VERBOSE=true 	: Run tests with verbose output
#   make clean         		: Delete temporary files
# *********************************************************************

# -------------------------------
# Configuration
# -------------------------------
PLATFORM        ?= nvidia
PLATFORM_DEFINE ?= -DPLATFORM_NVIDIA
STUDENT_SUFFIX  := cu
CFLAGS          := -std=c++17 -O3
KERNEL_FLAGS    :=
SHARED_KERNEL_DEP :=
EXTRA_LIBS     	:= 
COREX_ROOT      ?= /usr/local/corex
MUSA_ROOT       ?= /usr/local/musa

# Compiler & Tester object selection based on PLATFORM
ifeq ($(PLATFORM),nvidia)
    CC          	:= nvcc
    TEST_OBJ    	:= tester/tester_nv.o
	PLATFORM_DEFINE := -DPLATFORM_NVIDIA
else ifeq ($(PLATFORM),iluvatar)
    CC          	:= $(COREX_ROOT)/bin/clang++
	CFLAGS          := -std=c++17 -O3
    TEST_OBJ    	:= tester/tester_iluvatar.o
	PLATFORM_DEFINE := -DPLATFORM_ILUVATAR
	KERNEL_FLAGS    := -x ivcore
	EXTRA_LIBS		:= -I$(COREX_ROOT)/include -L$(COREX_ROOT)/lib64 -Wl,-rpath,$(COREX_ROOT)/lib64 -lcudart -fPIC
else ifeq ($(PLATFORM),moore)
    CC          	:= $(MUSA_ROOT)/bin/mcc
	CFLAGS          := -std=c++11 -O3
    TEST_OBJ    	:= tester/tester_moore.o
	STUDENT_SUFFIX  := mu
	SHARED_KERNEL_DEP := src/kernels.cu
	PLATFORM_DEFINE := -DPLATFORM_MOORE
	KERNEL_FLAGS    := -I$(MUSA_ROOT)/include
	EXTRA_LIBS		:= -I$(MUSA_ROOT)/include -L$(MUSA_ROOT)/lib -Wl,-rpath,$(MUSA_ROOT)/lib -lmusart
else ifeq ($(PLATFORM),metax)
    CC          	:= mxcc
    TEST_OBJ    	:= tester/tester_metax.o
	STUDENT_SUFFIX  := maca
	SHARED_KERNEL_DEP := src/kernels.cu
	PLATFORM_DEFINE := -DPLATFORM_METAX
else
    $(error Unsupported PLATFORM '$(PLATFORM)' (expected: nvidia, iluvatar, moore, metax))
endif

# Keep outputs isolated so switching PLATFORM never reuses another vendor's
# object or executable.
BUILD_ROOT       ?= build
BUILD_DIR        := $(BUILD_ROOT)/$(PLATFORM)
CLEAN_ROOT       := $(abspath $(BUILD_ROOT))
TARGET          	:= $(BUILD_DIR)/test_kernels
# Kernel implementation
STUDENT_SRC     	:= src/kernels.$(STUDENT_SUFFIX) 
# Compiled student object
STUDENT_OBJ  		:= $(BUILD_DIR)/kernels.o
# Tester's actual verbose argument (e.g., --verbose, -v)
TEST_VERBOSE_FLAG 	:= --verbose
# User-provided verbose mode (true/false; default: false)
VERBOSE         	:=  

# -------------------------------
# Process User Input (VERBOSE → Tester Flag)
# -------------------------------
# Translates `VERBOSE=true` (case-insensitive) to the tester's verbose flag.
# If VERBOSE is not "true" (or empty), no flag is passed.
VERBOSE_ARG := $(if $(filter true True TRUE, $(VERBOSE)), $(TEST_VERBOSE_FLAG), )

# -------------------------------
# Phony Targets
# -------------------------------
.PHONY: all build run clean

# Default target: Build + run tests (non-verbose)
all: build run

# Build target: Compile student code + link with test logic
build: $(TARGET)

# Run target: Execute tests (supports `VERBOSE=true` for verbose output)
run: $(TARGET)
	@echo "=== Running tests (output from $(STUDENT_OBJ)) ==="
	@# Show verbose mode status (friendly for users)
	@if [ -n "$(VERBOSE_ARG)" ]; then \
	    echo "=== Verbose mode: Enabled (using '$(TEST_VERBOSE_FLAG)') ==="; \
	else \
	    echo "=== Verbose mode: Disabled ==="; \
	fi
	./$(TARGET) $(VERBOSE_ARG)

# Clean target: Delete current and legacy build outputs
clean:
	@echo "=== Cleaning temporary files ==="
	@case "$(CLEAN_ROOT)" in "$(CURDIR)/"*) ;; \
	  *) echo "Refusing to clean outside the repository: $(CLEAN_ROOT)" >&2; \
	     exit 2 ;; \
	esac
	rm -rf -- "$(CLEAN_ROOT)"
	rm -f test_kernels src/*.o

# -------------------------------
# Dependency Rules (Core Logic)
# -------------------------------
# Generate executable: Link kernel code (kernels.o) with test logic (tester.o)
$(TARGET): $(STUDENT_OBJ) $(TEST_OBJ)
	@echo "=== Linking executable (student code + test logic) ==="
	$(CC) $(CFLAGS) $(PLATFORM_DEFINE) -o $@ $^ $(EXTRA_LIBS)

# The MACA and MUSA entry points include kernels.cu, so list it explicitly to
# rebuild their objects whenever the shared implementation changes.
$(STUDENT_OBJ): $(STUDENT_SRC) $(SHARED_KERNEL_DEP)
	@echo "=== Compiling student code ($(STUDENT_SRC)) ==="
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(PLATFORM_DEFINE) $(KERNEL_FLAGS) -c $< -o $@
