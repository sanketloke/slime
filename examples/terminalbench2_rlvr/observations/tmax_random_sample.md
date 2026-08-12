# Reproducible TMAX task sample

- Dataset revision: `7b090eca98bf351356bc1c64290c5c4a09f2f98c`
- Sampling seed: `20260812`
- Sample size: `8` of `14601` rows
- Parquet SHA-256: `d84504e4d41f6d7b0f16c9c93b2130fc051b29ffda54d3d366257975e4a3be11`
- Task bundle SHA-256: `8e0fcfb61ea62ad234423bafa3c2e60cf16239e8be8a072daf950cf64cf7f016`

These are exact dataset artifacts for inspection only. Do not execute setup or test scripts outside an isolated sandbox.

## 1. `task_000458_f497a0ac`

Image: `hamishi740/swerl-tmax-v3:f00d68740695`

### Instruction

<pre>You are a data scientist working on a C-based data processing pipeline. We have a simple custom C program that normalizes tabular data (standardization: subtracting the mean and dividing by the standard population deviation) and splits it into a training and a test set.

However, a junior developer introduced a &quot;data leakage&quot; bug: the program calculates the mean and standard deviation using the *entire* dataset (train + test) before splitting, instead of calculating the statistics strictly on the training set and applying them to both.

Your tasks are:
1. Review the code in `/home/user/cleaner.c`. Fix the data leakage bug so that the mean and standard deviation are calculated *only* using the training portion (the first 80% of the rows, as hardcoded). These training statistics should then be used to normalize both the training and test rows.
2. Compile your corrected C code into an executable named `/home/user/cleaner`.
3. Run the executable on `/home/user/data.csv`. It should automatically generate `/home/user/train_norm.csv` and `/home/user/test_norm.csv` with the normalized values formatted to 4 decimal places.
4. To measure inference and processing performance, write a benchmark script `/home/user/benchmark.sh` that runs the `cleaner` executable 20 times. It should record the execution time of each run. Calculate the average execution time (in seconds) and write this single float value to `/home/user/benchmark_avg.txt`.

The CSV files must contain the original indices and the newly normalized values, separated by a comma. Do not change the 80/20 split logic, only the calculation of the statistical parameters.</pre>

### Setup

<pre>#!/bin/bash
set -e
export DEBIAN_FRONTEND=noninteractive
    apt-get update &amp;&amp; apt-get install -y python3 python3-pip gcc libc6-dev
    pip3 install pytest

    mkdir -p /home/user

    # Create dataset.csv
    cat &lt;&lt; &#x27;EOF&#x27; &gt; /home/user/data.csv
0,10.0
1,20.0
2,30.0
3,40.0
4,50.0
5,60.0
6,70.0
7,80.0
8,90.0
9,100.0
EOF

    # Create cleaner.c with the leakage bug
    cat &lt;&lt; &#x27;EOF&#x27; &gt; /home/user/cleaner.c
#include &lt;stdio.h&gt;
#include &lt;stdlib.h&gt;
#include &lt;math.h&gt;

#define MAX_ROWS 1000

int main(int argc, char *argv[]) {
    if (argc &lt; 2) return 1;
    FILE *f = fopen(argv[1], &quot;r&quot;);
    if (!f) return 1;

    int ids[MAX_ROWS];
    double vals[MAX_ROWS];
    int count = 0;

    while (fscanf(f, &quot;%d,%lf&quot;, &amp;ids[count], &amp;vals[count]) == 2) {
        count++;
    }
    fclose(f);

    int train_count = (int)(count * 0.8);

    // BUG: Data leakage! Calculating mean over the ENTIRE dataset
    double sum = 0;
    for (int i = 0; i &lt; count; i++) {
        sum += vals[i];
    }
    double mean = sum / count;

    // BUG: Data leakage! Calculating std over the ENTIRE dataset
    double sq_diff_sum = 0;
    for (int i = 0; i &lt; count; i++) {
        sq_diff_sum += (vals[i] - mean) * (vals[i] - mean);
    }
    double std = sqrt(sq_diff_sum / count);

    FILE *f_train = fopen(&quot;train_norm.csv&quot;, &quot;w&quot;);
    for (int i = 0; i &lt; train_count; i++) {
        fprintf(f_train, &quot;%d,%.4f\n&quot;, ids[i], (vals[i] - mean) / std);
    }
    fclose(f_train);

    FILE *f_test = fopen(&quot;test_norm.csv&quot;, &quot;w&quot;);
    for (int i = train_count; i &lt; count; i++) {
        fprintf(f_test, &quot;%d,%.4f\n&quot;, ids[i], (vals[i] - mean) / std);
    }
    fclose(f_test);

    return 0;
}
EOF

    useradd -m -s /bin/bash user || true
    chmod -R 777 /home/user</pre>

### Verifier

<pre>#!/bin/bash
set -e
mkdir -p /logs/verifier

cat &lt;&lt; &#x27;TEST_EOF&#x27; &gt; /tmp/test_final_state.py
# test_final_state.py

import os
import pytest

def test_executable_exists():
    &quot;&quot;&quot;Test that the compiled C program exists and is executable.&quot;&quot;&quot;
    executable_path = &quot;/home/user/cleaner&quot;
    assert os.path.exists(executable_path), f&quot;Executable {executable_path} is missing.&quot;
    assert os.access(executable_path, os.X_OK), f&quot;File {executable_path} is not executable.&quot;

def test_normalized_csv_files_exist():
    &quot;&quot;&quot;Test that the output CSV files exist.&quot;&quot;&quot;
    assert os.path.exists(&quot;/home/user/train_norm.csv&quot;), &quot;/home/user/train_norm.csv is missing.&quot;
    assert os.path.exists(&quot;/home/user/test_norm.csv&quot;), &quot;/home/user/test_norm.csv is missing.&quot;

def test_test_norm_csv_contents():
    &quot;&quot;&quot;Test that test_norm.csv has the correct normalized values (no data leakage).&quot;&quot;&quot;
    expected_content = &quot;8,1.9640\n9,2.4004&quot;
    with open(&quot;/home/user/test_norm.csv&quot;, &quot;r&quot;) as f:
        content = f.read().strip()

    assert content == expected_content, f&quot;Contents of test_norm.csv are incorrect. Expected:\n{expected_content}\nGot:\n{content}&quot;

def test_train_norm_csv_contents():
    &quot;&quot;&quot;Test that train_norm.csv has the correct normalized values.&quot;&quot;&quot;
    expected_lines = [
        &quot;0,-1.5275&quot;,
        &quot;1,-1.0911&quot;,
        &quot;2,-0.6547&quot;,
        &quot;3,-0.2182&quot;,
        &quot;4,0.2182&quot;,
        &quot;5,0.6547&quot;,
        &quot;6,1.0911&quot;,
        &quot;7,1.5275&quot;
    ]
    with open(&quot;/home/user/train_norm.csv&quot;, &quot;r&quot;) as f:
        lines = f.read().strip().split(&#x27;\n&#x27;)

    assert len(lines) == 8, f&quot;Expected 8 lines in train_norm.csv, got {len(lines)}.&quot;
    for i, expected in enumerate(expected_lines):
        assert lines[i] == expected, f&quot;Line {i+1} in train_norm.csv is incorrect. Expected {expected}, got {lines[i]}.&quot;

def test_benchmark_script_exists():
    &quot;&quot;&quot;Test that the benchmark script exists.&quot;&quot;&quot;
    assert os.path.exists(&quot;/home/user/benchmark.sh&quot;), &quot;/home/user/benchmark.sh is missing.&quot;

def test_benchmark_avg_exists_and_valid():
    &quot;&quot;&quot;Test that benchmark_avg.txt exists and contains a valid float.&quot;&quot;&quot;
    avg_file = &quot;/home/user/benchmark_avg.txt&quot;
    assert os.path.exists(avg_file), f&quot;{avg_file} is missing.&quot;

    with open(avg_file, &quot;r&quot;) as f:
        content = f.read().strip()

    assert content != &quot;&quot;, f&quot;{avg_file} is empty.&quot;

    try:
        avg_val = float(content)
    except ValueError:
        pytest.fail(f&quot;Contents of {avg_file} (&#x27;{content}&#x27;) cannot be parsed as a float.&quot;)

    assert avg_val &gt;= 0.0, &quot;Average execution time should be non-negative.&quot;
TEST_EOF

if python3 -m pytest /tmp/test_final_state.py -x --tb=short 2&gt;&amp;1; then
    echo &quot;1&quot; &gt; /logs/verifier/reward.txt
else
    echo &quot;0&quot; &gt; /logs/verifier/reward.txt
fi</pre>

## 2. `task_000579_48a0a108`

Image: `hamishi740/swerl-tmax-v3:a1e2852d58a1`

### Instruction

<pre>You are a systems programmer working on a hybrid C/Rust project. We have a highly optimized C function for computing the next term in a Hailstone (Collatz) sequence, but the build process is broken, and the Rust wrapper is incomplete. 

Your task is to fix the C library build, complete the Rust FFI bindings, implement a custom data structure, and compute a specific mathematical result.

Here is the setup in `/home/user/hailstone_ffi/`:
1. `/home/user/hailstone_ffi/c_src/fast_math.c` - Contains the optimized C implementation.
2. `/home/user/hailstone_ffi/c_src/fast_math.h` - Contains the signature: `uint64_t next_hailstone(uint64_t n);`
3. `/home/user/hailstone_ffi/c_src/Makefile` - Supposed to build a static library `libfastmath.a`, but it contains a critical error in how it archives the object files.
4. `/home/user/hailstone_ffi/rust_src/` - A Cargo project.

You need to perform the following steps:
1. **Fix the Makefile**: Modify `/home/user/hailstone_ffi/c_src/Makefile` so that `make` correctly builds a valid static library archive `libfastmath.a` using `ar`.
2. **Configure Rust Linking**: Write a `/home/user/hailstone_ffi/rust_src/build.rs` that instructs Cargo to search for and statically link `fastmath` from the `c_src` directory.
3. **Write the Rust FFI and Iterator**: 
   In `/home/user/hailstone_ffi/rust_src/src/lib.rs`, declare the FFI binding to `next_hailstone`.
   Then, design a custom data structure `pub struct HailstoneSeq` that implements the `Iterator` trait over `u64`. 
   - It should be initialized with a starting value `n`.
   - Each call to `next()` should yield the *current* value, and then use the C FFI function to compute the next value.
   - The iterator must terminate (return `None`) *after* it yields the value `1`.
4. **Compute the Target Benchmark**:
   Write `/home/user/hailstone_ffi/rust_src/src/main.rs`. Using your custom iterator, find the **maximum value** reached in the Hailstone sequence starting with `n = 77031`. 
   Write this maximum `u64` value as plain text to `/home/user/result.txt`.

Ensure your Rust code compiles cleanly and outputs the correct mathematical result to the requested file.</pre>

### Setup

<pre>#!/bin/bash
set -e
export DEBIAN_FRONTEND=noninteractive
    apt-get update &amp;&amp; apt-get install -y python3 python3-pip gcc make curl
    pip3 install pytest

    export RUSTUP_HOME=/opt/rust
    export CARGO_HOME=/opt/cargo
    curl --proto &#x27;=https&#x27; --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
    chmod -R 777 /opt/rust /opt/cargo

    mkdir -p /home/user/hailstone_ffi/c_src
    mkdir -p /home/user/hailstone_ffi/rust_src/src

    cat &lt;&lt; &#x27;EOF&#x27; &gt; /home/user/hailstone_ffi/c_src/fast_math.c
#include &lt;stdint.h&gt;
uint64_t next_hailstone(uint64_t n) {
    if (n % 2 == 0) return n / 2;
    return 3 * n + 1;
}
EOF

    cat &lt;&lt; &#x27;EOF&#x27; &gt; /home/user/hailstone_ffi/c_src/fast_math.h
#include &lt;stdint.h&gt;
uint64_t next_hailstone(uint64_t n);
EOF

    cat &lt;&lt; &#x27;EOF&#x27; &gt; /home/user/hailstone_ffi/c_src/Makefile
all: libfastmath.a

libfastmath.a: fast_math.o
	gcc -o libfastmath.a fast_math.o  # BUG: Should be ar rcs libfastmath.a fast_math.o

fast_math.o: fast_math.c
	gcc -c -O3 fast_math.c -o fast_math.o

clean:
	rm -f *.o *.a
EOF

    cat &lt;&lt; &#x27;EOF&#x27; &gt; /home/user/hailstone_ffi/rust_src/Cargo.toml
[package]
name = &quot;hailstone_rust&quot;
version = &quot;0.1.0&quot;
edition = &quot;2021&quot;

[dependencies]
EOF

    cat &lt;&lt; &#x27;EOF&#x27; &gt; /home/user/hailstone_ffi/rust_src/src/lib.rs
// Skeleton
EOF

    cat &lt;&lt; &#x27;EOF&#x27; &gt; /home/user/hailstone_ffi/rust_src/src/main.rs
// Skeleton
EOF

    useradd -m -s /bin/bash user || true
    chmod -R 777 /home/user</pre>

### Verifier

<pre>#!/bin/bash
set -e
mkdir -p /logs/verifier

cat &lt;&lt; &#x27;TEST_EOF&#x27; &gt; /tmp/test_final_state.py
# test_final_state.py

import os
import pytest

def compute_max_hailstone(start: int) -&gt; int:
    n = start
    max_val = n
    while n != 1:
        if n % 2 == 0:
            n = n // 2
        else:
            n = 3 * n + 1
        if n &gt; max_val:
            max_val = n
    return max_val

def test_result_file():
    expected_max = compute_max_hailstone(77031)
    result_path = &quot;/home/user/result.txt&quot;

    assert os.path.isfile(result_path), f&quot;Result file {result_path} is missing.&quot;

    with open(result_path, &quot;r&quot;) as f:
        content = f.read().strip()

    assert content == str(expected_max), f&quot;Expected maximum value {expected_max}, but got &#x27;{content}&#x27; in {result_path}.&quot;

def test_makefile_fixed():
    makefile_path = &quot;/home/user/hailstone_ffi/c_src/Makefile&quot;
    assert os.path.isfile(makefile_path), f&quot;Makefile {makefile_path} is missing.&quot;

    with open(makefile_path, &quot;r&quot;) as f:
        content = f.read()

    assert &quot;ar &quot; in content and &quot;libfastmath.a&quot; in content, &quot;Makefile does not seem to be fixed to use &#x27;ar&#x27; for creating the static library.&quot;
    assert &quot;gcc -o libfastmath.a&quot; not in content, &quot;Makefile still contains the buggy &#x27;gcc -o libfastmath.a&#x27; line.&quot;

def test_build_rs_exists():
    build_rs_path = &quot;/home/user/hailstone_ffi/rust_src/build.rs&quot;
    assert os.path.isfile(build_rs_path), f&quot;build.rs {build_rs_path} is missing.&quot;

    with open(build_rs_path, &quot;r&quot;) as f:
        content = f.read()

    assert &quot;cargo:rustc-link-search=&quot; in content or &quot;cargo:rustc-link-lib=&quot; in content, &quot;build.rs does not contain Cargo linking instructions.&quot;

def test_rust_files_modified():
    lib_path = &quot;/home/user/hailstone_ffi/rust_src/src/lib.rs&quot;
    main_path = &quot;/home/user/hailstone_ffi/rust_src/src/main.rs&quot;

    assert os.path.isfile(lib_path), f&quot;{lib_path} is missing.&quot;
    assert os.path.isfile(main_path), f&quot;{main_path} is missing.&quot;

    with open(lib_path, &quot;r&quot;) as f:
        lib_content = f.read()
    with open(main_path, &quot;r&quot;) as f:
        main_content = f.read()

    assert &quot;Iterator&quot; in lib_content and &quot;next&quot; in lib_content, &quot;lib.rs does not seem to implement the Iterator trait.&quot;
    assert &quot;extern&quot; in lib_content or &quot;extern&quot; in main_content, &quot;No FFI &#x27;extern&#x27; block found in the Rust source files.&quot;
TEST_EOF

if python3 -m pytest /tmp/test_final_state.py -x --tb=short 2&gt;&amp;1; then
    echo &quot;1&quot; &gt; /logs/verifier/reward.txt
else
    echo &quot;0&quot; &gt; /logs/verifier/reward.txt
fi</pre>

## 3. `task_002657_4459194c`

Image: `hamishi740/swerl-tmax-v3:a2132bfd760b`

### Instruction

<pre>You are an AI assistant helping a researcher organize and process dataset logs. 

The researcher has received a chunked, multi-part zip archive containing binary sensor data, located in `/home/user/dataset/`. The main archive file is `/home/user/dataset/archive.zip` (along with its split parts). 

Your task is to:
1. Reassemble and extract the multi-part archive to get the inner file `measurements.bin`. You may use any command-line tools available.
2. Write a C++ program at `/home/user/process.cpp` that reads `measurements.bin` using memory-mapped I/O (`mmap`). Memory mapping is strictly required by the researcher for performance reasons on larger datasets.
3. The binary file `measurements.bin` consists of contiguous 16-byte records. Each record is tightly packed (little-endian) with the following structure:
   - `id`: unsigned 32-bit integer
   - `timestamp`: unsigned 64-bit integer
   - `value`: 32-bit float
4. The C++ program must iterate through the memory-mapped file, find all records where `value &gt;= 80.0`, and write them out to a CSV file located at `/home/user/high_values.csv`.
5. The output CSV must have a header `id,timestamp,value` and format the float value to exactly 2 decimal places. 

Compile your C++ program and run it so that the `/home/user/high_values.csv` file is successfully generated. Ensure all paths are absolute and your C++ program cleanly handles file descriptors and memory unmapping.</pre>

### Setup

<pre>#!/bin/bash
set -e
export DEBIAN_FRONTEND=noninteractive
    apt-get update &amp;&amp; apt-get install -y python3 python3-pip zip unzip p7zip-full g++
    pip3 install pytest

    useradd -m -s /bin/bash user || true

    mkdir -p /home/user/dataset
    cd /home/user/dataset

    # Generate binary file
    python3 -c &quot;
import struct
with open(&#x27;measurements.bin&#x27;, &#x27;wb&#x27;) as f:
    for i in range(1000):
        val = float(i * 0.1)
        # &lt;IQf is little-endian: uint32, uint64, float
        f.write(struct.pack(&#x27;&lt;IQf&#x27;, i, 1600000000+i, val))
&quot;

    # Create dummy file to make the total size &gt; 64k so zip -s 64k will actually split
    dd if=/dev/zero of=dummy.bin bs=1K count=100

    # Create multi-part zip (64KB parts, minimum allowed by standard zip)
    zip -s 64k archive.zip measurements.bin dummy.bin
    rm measurements.bin dummy.bin

    chmod -R 777 /home/user</pre>

### Verifier

<pre>#!/bin/bash
set -e
mkdir -p /logs/verifier

cat &lt;&lt; &#x27;TEST_EOF&#x27; &gt; /tmp/test_final_state.py
# test_final_state.py
import os
import pytest

def test_cpp_file_exists_and_uses_mmap():
    &quot;&quot;&quot;Verify that the C++ source file exists and uses mmap.&quot;&quot;&quot;
    cpp_path = &quot;/home/user/process.cpp&quot;
    assert os.path.isfile(cpp_path), f&quot;C++ source file missing at {cpp_path}&quot;

    with open(cpp_path, &quot;r&quot;, encoding=&quot;utf-8&quot;) as f:
        content = f.read()

    assert &quot;mmap&quot; in content, &quot;The C++ program must use memory-mapped I/O (mmap).&quot;

def test_csv_output_exists():
    &quot;&quot;&quot;Verify that the output CSV file exists.&quot;&quot;&quot;
    csv_path = &quot;/home/user/high_values.csv&quot;
    assert os.path.isfile(csv_path), f&quot;Output CSV file missing at {csv_path}&quot;

def test_csv_contents():
    &quot;&quot;&quot;Verify that the output CSV contains the correct header and records.&quot;&quot;&quot;
    csv_path = &quot;/home/user/high_values.csv&quot;
    if not os.path.isfile(csv_path):
        pytest.fail(f&quot;File {csv_path} does not exist.&quot;)

    with open(csv_path, &quot;r&quot;, encoding=&quot;utf-8&quot;) as f:
        lines = [line.strip() for line in f if line.strip()]

    assert len(lines) &gt; 0, &quot;The CSV file is empty.&quot;
    assert lines[0] == &quot;id,timestamp,value&quot;, &quot;The CSV header is incorrect.&quot;

    expected_lines = [&quot;id,timestamp,value&quot;]
    for i in range(800, 1000):
        val = float(i * 0.1)
        expected_lines.append(f&quot;{i},{1600000000 + i},{val:.2f}&quot;)

    assert len(lines) == len(expected_lines), f&quot;Expected {len(expected_lines)} lines, but got {len(lines)}.&quot;

    for i, (actual, expected) in enumerate(zip(lines, expected_lines)):
        assert actual == expected, f&quot;Mismatch at line {i + 1}: expected &#x27;{expected}&#x27;, got &#x27;{actual}&#x27;&quot;
TEST_EOF

if python3 -m pytest /tmp/test_final_state.py -x --tb=short 2&gt;&amp;1; then
    echo &quot;1&quot; &gt; /logs/verifier/reward.txt
else
    echo &quot;0&quot; &gt; /logs/verifier/reward.txt
fi</pre>

## 4. `task_007675_5d3d4219`

Image: `hamishi740/swerl-tmax-v3:1df2422522e8`

### Instruction

<pre>You are a data scientist tasked with cleaning a large dataset using only standard Linux command-line tools. An automated pipeline has been downloading sensor data, but there is a known issue where data-type coercion silently corrupts high-precision identifiers when processed incorrectly.

Your objective is to write a Bash script at `/home/user/clean.sh` that processes a dataset (`/home/user/raw_data.csv`). You must strictly use Bash and standard CLI tools (like `awk`, `sed`, `grep`, `bc`, `zstd`, `tar`, etc.). Do NOT use Python, R, Perl, or Ruby.

The script must perform the following operations:

1. **Storage Management:** Before processing, compress `/home/user/raw_data.csv` into a Zstandard-compressed tarball located at `/home/user/archive/backup.tar.zst`. You will need to create the `archive` directory.
2. **Dimensionality Reduction (Feature Selection):** Read the CSV and dynamically identify and drop any column where *every* data row (excluding the header) contains the value `NaN`. 
3. **Imputation:** For the remaining columns, replace any instance of `NaN` with `0.0`.
4. **Numerical Accuracy Verification:** The first column is `ID`, which contains 19-digit integers. Standard processing tools often silently coerce these into double-precision floats, losing precision. Calculate the exact, precision-lossless sum of all the `ID` values (excluding the header). Write this exact sum to `/home/user/id_sum.txt`.
5. **Output:** Save the final cleaned, dimension-reduced CSV (with `NaN`s imputed) to `/home/user/cleaned_data.csv`. Keep the header intact.

Make sure your script is executable (`chmod +x /home/user/clean.sh`) and run it so the expected output files are generated.

**Constraints:**
- The input CSV is comma-separated.
- The `id_sum.txt` must contain only the exact integer sum and a newline.
- Do not hardcode the column indices to drop; your script must deduce which columns are entirely `NaN` by inspecting the data.</pre>

### Setup

<pre>#!/bin/bash
set -e
export DEBIAN_FRONTEND=noninteractive
apt-get update &amp;&amp; apt-get install -y python3 python3-pip zstd bc tar gawk sed grep coreutils
pip3 install pytest

useradd -m -s /bin/bash user || true

cat &lt;&lt; &#x27;EOF&#x27; &gt; /home/user/setup.sh
#!/bin/bash
echo &quot;ID,SensorA,SensorB,SensorC&quot; &gt; /home/user/raw_data.csv
for i in $(seq 1 1000); do
    id=$((9000000000000000000 + i))

    if (( i % 10 == 0 )); then
        sa=&quot;NaN&quot;
    else
        sa=&quot;1.$i&quot;
    fi

    sb=&quot;NaN&quot;
    sc=&quot;2.$i&quot;

    echo &quot;$id,$sa,$sb,$sc&quot; &gt;&gt; /home/user/raw_data.csv
done
EOF

/bin/bash /home/user/setup.sh
rm /home/user/setup.sh

chmod -R 777 /home/user</pre>

### Verifier

<pre>#!/bin/bash
set -e
mkdir -p /logs/verifier

cat &lt;&lt; &#x27;TEST_EOF&#x27; &gt; /tmp/test_final_state.py
# test_final_state.py

import os
import pytest

ARCHIVE_PATH = &quot;/home/user/archive/backup.tar.zst&quot;
ID_SUM_PATH = &quot;/home/user/id_sum.txt&quot;
CLEANED_DATA_PATH = &quot;/home/user/cleaned_data.csv&quot;

def test_archive_exists():
    &quot;&quot;&quot;Test that the raw data was compressed into the expected archive.&quot;&quot;&quot;
    assert os.path.isfile(ARCHIVE_PATH), f&quot;Archive not found at {ARCHIVE_PATH}&quot;

def test_id_sum_correct():
    &quot;&quot;&quot;Test that the exact precision-lossless sum of IDs is correct.&quot;&quot;&quot;
    assert os.path.isfile(ID_SUM_PATH), f&quot;ID sum file not found at {ID_SUM_PATH}&quot;
    with open(ID_SUM_PATH, &#x27;r&#x27;) as f:
        actual_sum = f.read().strip()

    expected_sum = &quot;9000000000000000500500&quot;
    assert actual_sum == expected_sum, f&quot;Sum mismatch: Expected {expected_sum}, got {actual_sum}&quot;

def test_cleaned_data_exists():
    &quot;&quot;&quot;Test that the cleaned data file exists.&quot;&quot;&quot;
    assert os.path.isfile(CLEANED_DATA_PATH), f&quot;Cleaned data not found at {CLEANED_DATA_PATH}&quot;

def test_cleaned_data_columns():
    &quot;&quot;&quot;Test that the correct columns were dropped (SensorB).&quot;&quot;&quot;
    with open(CLEANED_DATA_PATH, &#x27;r&#x27;) as f:
        header = f.readline().strip()

    expected_header = &quot;ID,SensorA,SensorC&quot;
    assert header == expected_header, f&quot;Incorrect columns in cleaned data. Expected header &#x27;{expected_header}&#x27;, got &#x27;{header}&#x27;&quot;

def test_cleaned_data_imputation():
    &quot;&quot;&quot;Test that NaNs were correctly imputed to 0.0 and no NaNs remain.&quot;&quot;&quot;
    with open(CLEANED_DATA_PATH, &#x27;r&#x27;) as f:
        lines = f.read().splitlines()

    assert len(lines) == 1001, f&quot;Expected 1001 lines in {CLEANED_DATA_PATH}, found {len(lines)}&quot;

    for i, line in enumerate(lines):
        assert &quot;NaN&quot; not in line, f&quot;Found &#x27;NaN&#x27; in cleaned data at line {i + 1}: {line}&quot;

    # Check row 10 (index 10) to ensure NaN was imputed to 0.0
    row_10 = lines[10].split(&#x27;,&#x27;)
    assert row_10[1] == &quot;0.0&quot;, f&quot;Expected &#x27;0.0&#x27; for SensorA at row 10, got {row_10[1]}&quot;
TEST_EOF

if python3 -m pytest /tmp/test_final_state.py -x --tb=short 2&gt;&amp;1; then
    echo &quot;1&quot; &gt; /logs/verifier/reward.txt
else
    echo &quot;0&quot; &gt; /logs/verifier/reward.txt
fi</pre>

## 5. `task_009381_b03cf212`

Image: `hamishi740/swerl-tmax-v3:a4d16dcdafb8`

### Instruction

<pre>You are acting as a data analyst. I have two CSV files containing sales data in `/home/user/`:

1. `products.csv` with columns: `product_id,category,product_name`
2. `transactions.csv` with columns: `tx_id,product_id,tx_date,amount`

I need you to write a Bash script located at `/home/user/process_data.sh` that processes these CSV files and generates a JSON report at `/home/user/report.json`. You may use tools like `sqlite3`, `awk`, or `jq` inside your Bash script.

The script must perform the following logical operations:
1. **Aggregation:** Calculate the total sales `amount` for each `product_id`.
2. **Joining:** Map the `product_id` to its `category` and `product_name` using `products.csv`.
3. **Windowing / Ranking:** Rank the products within each `category` based on their total sales amount in descending order (highest sales gets rank 1). If there is a tie, order alphabetically by `product_name`.
4. **Filtering:** Keep only the top 2 products (rank 1 and 2) for each category.
5. **Pagination:** Extract only a &quot;page&quot; of categories. Sort all distinct categories alphabetically, and return only the 2nd and 3rd categories (i.e., offset 1, limit 2).
6. **Cross-representation Mapping:** Output the final result as a JSON array of objects. 

The output in `/home/user/report.json` must exactly match this structure:
```json
[
  {
    &quot;category&quot;: &quot;CategoryName&quot;,
    &quot;top_products&quot;: [
      {
        &quot;rank&quot;: 1,
        &quot;product_name&quot;: &quot;ProductName1&quot;,
        &quot;total_amount&quot;: 150.0
      },
      {
        &quot;rank&quot;: 2,
        &quot;product_name&quot;: &quot;ProductName2&quot;,
        &quot;total_amount&quot;: 120.5
      }
    ]
  }
]
```

Ensure your script is executable (`chmod +x /home/user/process_data.sh`) and can be run without any arguments. When executed, it should silently generate the `report.json` file.</pre>

### Setup

<pre>#!/bin/bash
set -e
export DEBIAN_FRONTEND=noninteractive
apt-get update &amp;&amp; apt-get install -y python3 python3-pip sqlite3 jq gawk
pip3 install pytest

mkdir -p /home/user
cd /home/user

cat &lt;&lt; &#x27;EOF&#x27; &gt; products.csv
product_id,category,product_name
101,Electronics,Laptop
102,Electronics,Smartphone
103,Electronics,Tablet
201,Books,Fiction Book
202,Books,Science Book
203,Books,History Book
301,Clothing,T-Shirt
302,Clothing,Jeans
303,Clothing,Jacket
401,Home,Blender
402,Home,Microwave
EOF

cat &lt;&lt; &#x27;EOF&#x27; &gt; transactions.csv
tx_id,product_id,tx_date,amount
1,101,2023-01-01,1000.00
2,102,2023-01-02,800.00
3,101,2023-01-03,1000.00
4,103,2023-01-04,300.00
5,201,2023-01-05,15.00
6,202,2023-01-06,25.00
7,203,2023-01-07,20.00
8,201,2023-01-08,15.00
9,301,2023-01-09,20.00
10,302,2023-01-10,50.00
11,303,2023-01-11,100.00
12,302,2023-01-12,50.00
13,401,2023-01-13,40.00
14,402,2023-01-14,90.00
15,102,2023-01-15,800.00
EOF

useradd -m -s /bin/bash user || true
chmod -R 777 /home/user</pre>

### Verifier

<pre>#!/bin/bash
set -e
mkdir -p /logs/verifier

cat &lt;&lt; &#x27;TEST_EOF&#x27; &gt; /tmp/test_final_state.py
# test_final_state.py

import os
import json
import pytest

def test_script_exists_and_executable():
    script_path = &quot;/home/user/process_data.sh&quot;
    assert os.path.isfile(script_path), f&quot;Script not found at {script_path}&quot;
    assert os.access(script_path, os.X_OK), f&quot;Script at {script_path} is not executable&quot;

def test_report_json_exists_and_valid():
    report_path = &quot;/home/user/report.json&quot;
    assert os.path.isfile(report_path), f&quot;Report file not found at {report_path}&quot;

    with open(report_path, &#x27;r&#x27;) as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError:
            pytest.fail(f&quot;File {report_path} does not contain valid JSON&quot;)

    assert isinstance(data, list), &quot;Root JSON element should be a list&quot;
    assert len(data) == 2, f&quot;Expected exactly 2 categories, found {len(data)}&quot;

    # Check first category (Clothing)
    cat1 = data[0]
    assert cat1.get(&quot;category&quot;) == &quot;Clothing&quot;, f&quot;Expected first category to be &#x27;Clothing&#x27;, got {cat1.get(&#x27;category&#x27;)}&quot;

    top_products_1 = cat1.get(&quot;top_products&quot;, [])
    assert len(top_products_1) == 2, &quot;Expected 2 top products for Clothing&quot;

    assert top_products_1[0].get(&quot;rank&quot;) == 1
    assert top_products_1[0].get(&quot;product_name&quot;) == &quot;Jacket&quot;
    assert float(top_products_1[0].get(&quot;total_amount&quot;)) == 100.0

    assert top_products_1[1].get(&quot;rank&quot;) == 2
    assert top_products_1[1].get(&quot;product_name&quot;) == &quot;Jeans&quot;
    assert float(top_products_1[1].get(&quot;total_amount&quot;)) == 100.0

    # Check second category (Electronics)
    cat2 = data[1]
    assert cat2.get(&quot;category&quot;) == &quot;Electronics&quot;, f&quot;Expected second category to be &#x27;Electronics&#x27;, got {cat2.get(&#x27;category&#x27;)}&quot;

    top_products_2 = cat2.get(&quot;top_products&quot;, [])
    assert len(top_products_2) == 2, &quot;Expected 2 top products for Electronics&quot;

    assert top_products_2[0].get(&quot;rank&quot;) == 1
    assert top_products_2[0].get(&quot;product_name&quot;) == &quot;Laptop&quot;
    assert float(top_products_2[0].get(&quot;total_amount&quot;)) == 2000.0

    assert top_products_2[1].get(&quot;rank&quot;) == 2
    assert top_products_2[1].get(&quot;product_name&quot;) == &quot;Smartphone&quot;
    assert float(top_products_2[1].get(&quot;total_amount&quot;)) == 1600.0
TEST_EOF

if python3 -m pytest /tmp/test_final_state.py -x --tb=short 2&gt;&amp;1; then
    echo &quot;1&quot; &gt; /logs/verifier/reward.txt
else
    echo &quot;0&quot; &gt; /logs/verifier/reward.txt
fi</pre>

## 6. `task_005616_374c3c00`

Image: `hamishi740/swerl-tmax-v3:ddf42301ad8c`

### Instruction

<pre>You are performing a local penetration test on a machine. You have discovered a directory `/home/user/vault/` containing a custom authentication script `service.py` and a hex-encoded file `low_priv.hex`.

The `service.py` script is used to generate and validate access tokens for a local privilege management service. Analyzing the script, you notice that the encryption key is derived from a weak 4-digit PIN (0000-9999). 

The `low_priv.hex` file contains the hex-encoded ciphertext of a valid token for the &quot;guest&quot; user. The original unencrypted token payload for this user is exactly: `{&quot;user&quot;: &quot;guest&quot;, &quot;role&quot;: &quot;guest&quot;}`.

Your task:
1. Write a Python script to brute-force the 4-digit PIN by attempting to decrypt the contents of `low_priv.hex` until it matches the known guest payload.
2. Once you have the PIN, generate a new encrypted token for the admin user. The payload must be exactly: `{&quot;user&quot;: &quot;admin&quot;, &quot;role&quot;: &quot;root&quot;}`.
3. Save the resulting encrypted admin token as a **hex-encoded string** to the file `/home/user/admin_token.txt`. 

Note: You may need to install the `pycryptodome` library (`pip install pycryptodome`) if it is not already installed.</pre>

### Setup

<pre>#!/bin/bash
set -e
export DEBIAN_FRONTEND=noninteractive
    apt-get update &amp;&amp; apt-get install -y python3 python3-pip
    pip3 install pytest pycryptodome

    mkdir -p /home/user/vault
    cd /home/user/vault

    cat &lt;&lt; &#x27;EOF&#x27; &gt; service.py
import json
import hashlib
from Crypto.Cipher import AES
from Crypto.Util.Padding import pad, unpad

IV = b&#x27;0123456789abcdef&#x27;

def get_key(pin: str) -&gt; bytes:
    # Key derived from a 4-digit PIN
    return hashlib.md5(pin.zfill(4).encode()).digest()

def encrypt_token(data: dict, pin: str) -&gt; bytes:
    key = get_key(pin)
    cipher = AES.new(key, AES.MODE_CBC, iv=IV)
    padded_data = pad(json.dumps(data).encode(), AES.block_size)
    return cipher.encrypt(padded_data)

def decrypt_token(ciphertext: bytes, pin: str) -&gt; dict:
    key = get_key(pin)
    cipher = AES.new(key, AES.MODE_CBC, iv=IV)
    decrypted = unpad(cipher.decrypt(ciphertext), AES.block_size)
    return json.loads(decrypted.decode())
EOF

    python3 -c &quot;
import service
import binascii
token = service.encrypt_token({&#x27;user&#x27;: &#x27;guest&#x27;, &#x27;role&#x27;: &#x27;guest&#x27;}, &#x27;7391&#x27;)
with open(&#x27;low_priv.hex&#x27;, &#x27;w&#x27;) as f:
    f.write(binascii.hexlify(token).decode())
&quot;

    useradd -m -s /bin/bash user || true
    chmod -R 777 /home/user</pre>

### Verifier

<pre>#!/bin/bash
set -e
mkdir -p /logs/verifier

cat &lt;&lt; &#x27;TEST_EOF&#x27; &gt; /tmp/test_final_state.py
# test_final_state.py

import os
import sys
import json
import binascii
import pytest

def test_admin_token_valid():
    &quot;&quot;&quot;Test that the admin token is correctly generated and saved.&quot;&quot;&quot;
    token_path = &#x27;/home/user/admin_token.txt&#x27;
    assert os.path.exists(token_path), f&quot;File {token_path} does not exist. Did you save the admin token?&quot;

    with open(token_path, &#x27;r&#x27;) as f:
        hex_data = f.read().strip()

    assert hex_data, f&quot;File {token_path} is empty.&quot;

    try:
        ciphertext = binascii.unhexlify(hex_data)
    except binascii.Error as e:
        pytest.fail(f&quot;Contents of {token_path} are not valid hex: {e}&quot;)

    # Import the service module to use its decryption logic
    vault_dir = &#x27;/home/user/vault&#x27;
    if vault_dir not in sys.path:
        sys.path.insert(0, vault_dir)

    try:
        import service
    except ImportError as e:
        pytest.fail(f&quot;Could not import service.py from {vault_dir}: {e}&quot;)

    # The PIN used in the setup is 7391
    expected_pin = &#x27;7391&#x27;

    try:
        payload = service.decrypt_token(ciphertext, expected_pin)
    except Exception as e:
        pytest.fail(f&quot;Failed to decrypt the token using the correct PIN. Is it encrypted properly? Error: {e}&quot;)

    assert isinstance(payload, dict), f&quot;Decrypted payload is not a JSON object, got: {type(payload)}&quot;
    assert payload.get(&#x27;user&#x27;) == &#x27;admin&#x27;, f&quot;Expected user &#x27;admin&#x27;, but got &#x27;{payload.get(&#x27;user&#x27;)}&#x27;&quot;
    assert payload.get(&#x27;role&#x27;) == &#x27;root&#x27;, f&quot;Expected role &#x27;root&#x27;, but got &#x27;{payload.get(&#x27;role&#x27;)}&#x27;&quot;
TEST_EOF

if python3 -m pytest /tmp/test_final_state.py -x --tb=short 2&gt;&amp;1; then
    echo &quot;1&quot; &gt; /logs/verifier/reward.txt
else
    echo &quot;0&quot; &gt; /logs/verifier/reward.txt
fi</pre>

## 7. `task_005313_21296c53`

Image: `hamishi740/swerl-tmax-v3:033626686a88`

### Instruction

<pre>You are a data analyst investigating a series of suspected money laundering rings using a multi-service data pipeline. 

Your environment has a startup script located at `/app/start_services.sh`. When executed, this script brings up a local MongoDB database on port 27017 and a mock banking API on port 5000. 

Your goal is to build a detector that analyzes transaction graphs to separate legitimate trading behavior from illicit money laundering cycles. 

You have been provided with two directories containing transaction data in CSV format:
1. `/home/user/corpora/clean/` - Contains CSV files of normal, legitimate transaction networks.
2. `/home/user/corpora/evil/` - Contains CSV files of transaction networks that feature money laundering. 

A money laundering network (&quot;EVIL&quot;) is defined strictly by the presence of a directed financial cycle (e.g., Account A -&gt; Account B -&gt; Account C -&gt; Account A) involving at least 3 distinct accounts, where the bottleneck (minimum) transaction amount in the cycle is greater than or equal to $50,000. 

Your tasks are:
1. Run `/app/start_services.sh` to ensure the background services are active.
2. Create a script at `/home/user/detector.py` (or `.js`, `.sh`, etc.) that takes a single command-line argument: the absolute path to a transaction CSV file.
3. The script must ingest the CSV into MongoDB, use NoSQL aggregation pipelines (such as `$graphLookup`) or in-memory graph projection (like NetworkX) to reverse engineer the transaction schema and find cycles.
4. The script must output exactly `EVIL` to standard output if the network contains a money laundering cycle matching the criteria above, or `CLEAN` if it does not.

You must ensure that your detector correctly classifies 100% of the CSV files in both the `clean` and `evil` directories.

The CSV files have the following headers: `source_account,target_account,timestamp,amount`.

Build your detector, test it against the corpora, and ensure your final script is located at `/home/user/detector.py`.</pre>

### Setup

<pre>#!/bin/bash
set -e
export DEBIAN_FRONTEND=noninteractive
    apt-get update &amp;&amp; apt-get install -y python3 python3-pip curl gnupg nodejs npm
    pip3 install pytest flask pymongo networkx pandas

    # Install MongoDB
    curl -fsSL https://pgp.mongodb.com/server-6.0.asc | gpg -o /usr/share/keyrings/mongodb-server-6.0.gpg --dearmor
    echo &quot;deb [ arch=amd64,arm64 signed-by=/usr/share/keyrings/mongodb-server-6.0.gpg ] https://repo.mongodb.org/apt/ubuntu jammy/mongodb-org/6.0 multiverse&quot; &gt; /etc/apt/sources.list.d/mongodb-org-6.0.list
    apt-get update &amp;&amp; apt-get install -y mongodb-org

    mkdir -p /app
    cat &lt;&lt; &#x27;EOF&#x27; &gt; /app/start_services.sh
#!/bin/bash
mkdir -p /data/db
mongod --fork --logpath /var/log/mongodb.log --dbpath /data/db
# Mock API
cat &lt;&lt; &#x27;APP&#x27; &gt; /app/api.py
from flask import Flask
app = Flask(__name__)
@app.route(&#x27;/health&#x27;)
def health(): return &quot;OK&quot;
if __name__ == &#x27;__main__&#x27;: app.run(port=5000)
APP
python3 /app/api.py &amp;
EOF
    chmod +x /app/start_services.sh

    mkdir -p /home/user/corpora/clean
    mkdir -p /home/user/corpora/evil

    # Clean 1: No cycles
    cat &lt;&lt; &#x27;EOF&#x27; &gt; /home/user/corpora/clean/graph1.csv
source_account,target_account,timestamp,amount
A,B,2023-01-01,60000
B,C,2023-01-02,60000
C,D,2023-01-03,60000
EOF

    # Clean 2: Cycle but amounts too low
    cat &lt;&lt; &#x27;EOF&#x27; &gt; /home/user/corpora/clean/graph2.csv
source_account,target_account,timestamp,amount
X,Y,2023-01-01,20000
Y,Z,2023-01-02,60000
Z,X,2023-01-03,60000
EOF

    # Evil 1: 3-node cycle &gt; 50000
    cat &lt;&lt; &#x27;EOF&#x27; &gt; /home/user/corpora/evil/graph1.csv
source_account,target_account,timestamp,amount
P,Q,2023-01-01,55000
Q,R,2023-01-02,60000
R,P,2023-01-03,50000
EOF

    # Evil 2: 4-node cycle &gt; 50000 alongside noise
    cat &lt;&lt; &#x27;EOF&#x27; &gt; /home/user/corpora/evil/graph2.csv
source_account,target_account,timestamp,amount
M,N,2023-01-01,10000
I,J,2023-01-01,70000
J,K,2023-01-02,80000
K,L,2023-01-03,75000
L,I,2023-01-04,90000
EOF

    useradd -m -s /bin/bash user || true
    chmod -R 777 /home/user</pre>

### Verifier

<pre>#!/bin/bash
set -e
mkdir -p /logs/verifier

cat &lt;&lt; &#x27;TEST_EOF&#x27; &gt; /tmp/test_final_state.py
# test_final_state.py

import os
import subprocess
import glob

def test_detector_exists():
    assert os.path.isfile(&#x27;/home/user/detector.py&#x27;), &quot;/home/user/detector.py does not exist.&quot;

def test_adversarial_corpus():
    detector_path = &#x27;/home/user/detector.py&#x27;

    clean_dir = &#x27;/home/user/corpora/clean&#x27;
    evil_dir = &#x27;/home/user/corpora/evil&#x27;

    clean_files = glob.glob(os.path.join(clean_dir, &#x27;*.csv&#x27;))
    evil_files = glob.glob(os.path.join(evil_dir, &#x27;*.csv&#x27;))

    assert len(clean_files) &gt; 0, f&quot;No clean CSV files found in {clean_dir}.&quot;
    assert len(evil_files) &gt; 0, f&quot;No evil CSV files found in {evil_dir}.&quot;

    clean_failures = []
    for cf in clean_files:
        try:
            result = subprocess.run(
                [&#x27;python3&#x27;, detector_path, cf],
                capture_output=True,
                text=True,
                timeout=15
            )
            output = result.stdout.strip()
            if output != &quot;CLEAN&quot;:
                clean_failures.append(os.path.basename(cf))
        except subprocess.TimeoutExpired:
            clean_failures.append(f&quot;{os.path.basename(cf)} (TIMEOUT)&quot;)
        except Exception as e:
            clean_failures.append(f&quot;{os.path.basename(cf)} (ERROR: {str(e)})&quot;)

    evil_failures = []
    for ef in evil_files:
        try:
            result = subprocess.run(
                [&#x27;python3&#x27;, detector_path, ef],
                capture_output=True,
                text=True,
                timeout=15
            )
            output = result.stdout.strip()
            if output != &quot;EVIL&quot;:
                evil_failures.append(os.path.basename(ef))
        except subprocess.TimeoutExpired:
            evil_failures.append(f&quot;{os.path.basename(ef)} (TIMEOUT)&quot;)
        except Exception as e:
            evil_failures.append(f&quot;{os.path.basename(ef)} (ERROR: {str(e)})&quot;)

    error_msgs = []
    if evil_failures:
        error_msgs.append(f&quot;{len(evil_failures)} of {len(evil_files)} evil bypassed: &quot; + &quot;, &quot;.join(evil_failures))
    if clean_failures:
        error_msgs.append(f&quot;{len(clean_failures)} of {len(clean_files)} clean modified: &quot; + &quot;, &quot;.join(clean_failures))

    if error_msgs:
        assert False, &quot; | &quot;.join(error_msgs)
TEST_EOF

if python3 -m pytest /tmp/test_final_state.py -x --tb=short 2&gt;&amp;1; then
    echo &quot;1&quot; &gt; /logs/verifier/reward.txt
else
    echo &quot;0&quot; &gt; /logs/verifier/reward.txt
fi</pre>

## 8. `task_006799_cc77b474`

Image: `hamishi740/swerl-tmax-v3:6be50a4831ec`

### Instruction

<pre>You have recently inherited a legacy sensor data ingestion pipeline located in `/home/user/pipeline`. The pipeline is supposed to extract UDP payloads from a network capture file, aggregate the floating-point sensor readings, and save the final report. However, the pipeline is currently broken and failing to produce the correct output.

Your goal is to debug and fix the pipeline so that it successfully runs and generates the correct output file at `/home/user/pipeline/output/results.txt`.

Here is what you know about the system:
1. The entry point is `/home/user/pipeline/run.sh`. You should be able to run `bash /home/user/pipeline/run.sh` without any errors.
2. The pipeline relies on an environment configuration file `config.env`. There appears to be a misconfiguration in how the data directory is defined or loaded, which breaks the shell script because the target directory (`raw data`) contains a space.
3. The script processes a packet capture file (`sensor.pcap`). The Python script `aggregate.py` extracts JSON payloads from UDP packets (destination port 5000). 
4. The aggregation logic in `aggregate.py` suffers from floating-point precision issues. It sums pairs of values like `0.1` and `0.2`, but downstream systems strictly require the output to be exact (e.g., `0.3`, not `0.30000000000000004`). You must modify the code to ensure precise decimal arithmetic is used instead of standard IEEE 754 floats.

Requirements:
- Fix the environment variable and shell script quoting issues so the pipeline gracefully handles directories with spaces.
- Fix the floating-point logic in `aggregate.py`.
- Ensure that running `/home/user/pipeline/run.sh` produces `/home/user/pipeline/output/results.txt`.
- The `results.txt` file must contain one line per packet payload processed, structured as `Packet &lt;N&gt;: ExactSum`.

Make any necessary modifications to the files in `/home/user/pipeline/` to accomplish this.</pre>

### Setup

<pre>#!/bin/bash
set -e
export DEBIAN_FRONTEND=noninteractive
    apt-get update &amp;&amp; apt-get install -y python3 python3-pip tcpdump
    pip3 install pytest scapy

    mkdir -p &quot;/home/user/pipeline/raw data&quot;
    mkdir -p &quot;/home/user/pipeline/output&quot;

    cat &lt;&lt; &#x27;EOF&#x27; &gt; /tmp/setup_pcap.py
from scapy.all import *
import json

packets = []
payloads = [
    {&quot;v1&quot;: 0.1, &quot;v2&quot;: 0.2},
    {&quot;v1&quot;: 0.15, &quot;v2&quot;: 0.15},
    {&quot;v1&quot;: 0.7, &quot;v2&quot;: 0.1}
]
for p in payloads:
    pkt = IP(dst=&quot;127.0.0.1&quot;)/UDP(dport=5000)/Raw(load=json.dumps(p).encode())
    packets.append(pkt)

wrpcap(&quot;/home/user/pipeline/raw data/sensor.pcap&quot;, packets)
EOF

    python3 /tmp/setup_pcap.py
    rm /tmp/setup_pcap.py

    cat &lt;&lt; &#x27;EOF&#x27; &gt; /home/user/pipeline/config.env
DATA_DIR=/home/user/pipeline/raw data
OUTPUT_DIR=/home/user/pipeline/output
EOF

    cat &lt;&lt; &#x27;EOF&#x27; &gt; /home/user/pipeline/run.sh
#!/bin/bash
source /home/user/pipeline/config.env

# Bug 1: Unquoted variables with spaces
for file in $(ls $DATA_DIR/*.pcap); do
    echo &quot;Processing $file&quot;
    python3 /home/user/pipeline/aggregate.py &quot;$file&quot; &gt; $OUTPUT_DIR/results.txt
done
EOF

    cat &lt;&lt; &#x27;EOF&#x27; &gt; /home/user/pipeline/aggregate.py
import sys
from scapy.all import rdpcap, UDP, Raw
import json

def process_pcap(filepath):
    packets = rdpcap(filepath)
    count = 1
    for pkt in packets:
        if UDP in pkt and pkt[UDP].dport == 5000 and Raw in pkt:
            try:
                data = json.loads(pkt[Raw].load.decode(&#x27;utf-8&#x27;))
                # Bug 2: Floating point precision issue
                total = data[&#x27;v1&#x27;] + data[&#x27;v2&#x27;]
                print(f&quot;Packet {count}: {total}&quot;)
                count += 1
            except Exception as e:
                pass

if __name__ == &quot;__main__&quot;:
    if len(sys.argv) &gt; 1:
        process_pcap(sys.argv[1])
EOF

    useradd -m -s /bin/bash user || true
    chmod -R 777 /home/user</pre>

### Verifier

<pre>#!/bin/bash
set -e
mkdir -p /logs/verifier

cat &lt;&lt; &#x27;TEST_EOF&#x27; &gt; /tmp/test_final_state.py
# test_final_state.py

import os
import subprocess
import pytest

def test_pipeline_execution_and_output():
    script_path = &quot;/home/user/pipeline/run.sh&quot;
    assert os.path.isfile(script_path), f&quot;Script not found: {script_path}&quot;

    # Execute the pipeline script
    result = subprocess.run(
        [&quot;bash&quot;, script_path],
        cwd=&quot;/home/user/pipeline&quot;,
        capture_output=True,
        text=True
    )
    assert result.returncode == 0, f&quot;run.sh failed to execute. stderr: {result.stderr}&quot;

    output_file = &quot;/home/user/pipeline/output/results.txt&quot;
    assert os.path.isfile(output_file), f&quot;Output file not generated at expected path: {output_file}&quot;

    with open(output_file, &quot;r&quot;) as f:
        lines = [line.strip() for line in f if line.strip()]

    assert len(lines) == 3, f&quot;Expected exactly 3 lines of output, but got {len(lines)}: {lines}&quot;

    # Verify no floating point anomalies are present in the strings
    for i, line in enumerate(lines, start=1):
        assert &quot;0.30000000000000004&quot; not in line, f&quot;Floating point anomaly found in output line {i}: {line}&quot;

    # Extract the summed values
    try:
        val1 = lines[0].split(&quot;:&quot;)[1].strip()
        val2 = lines[1].split(&quot;:&quot;)[1].strip()
        val3 = lines[2].split(&quot;:&quot;)[1].strip()
    except IndexError:
        pytest.fail(f&quot;Output lines are not formatted as &#x27;Packet &lt;N&gt;: &lt;Sum&gt;&#x27;. Got: {lines}&quot;)

    # Verify string representations to ensure precision correctness
    assert val1 in [&quot;0.3&quot;, &quot;0.30&quot;], f&quot;Packet 1 value incorrect or imprecise: {val1}&quot;
    assert val2 in [&quot;0.3&quot;, &quot;0.30&quot;], f&quot;Packet 2 value incorrect or imprecise: {val2}&quot;
    assert val3 in [&quot;0.8&quot;, &quot;0.80&quot;], f&quot;Packet 3 value incorrect or imprecise: {val3}&quot;

    # Verify prefix formatting
    assert lines[0].startswith(&quot;Packet 1:&quot;), f&quot;Line 1 prefix incorrect: {lines[0]}&quot;
    assert lines[1].startswith(&quot;Packet 2:&quot;), f&quot;Line 2 prefix incorrect: {lines[1]}&quot;
    assert lines[2].startswith(&quot;Packet 3:&quot;), f&quot;Line 3 prefix incorrect: {lines[2]}&quot;
TEST_EOF

if python3 -m pytest /tmp/test_final_state.py -x --tb=short 2&gt;&amp;1; then
    echo &quot;1&quot; &gt; /logs/verifier/reward.txt
else
    echo &quot;0&quot; &gt; /logs/verifier/reward.txt
fi</pre>
