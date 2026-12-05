1) Imports and setup

Enables future-style annotations.
Helps Python 3.11+ handle type hints like "TestsetConfig" without requiring quotes in all places.
This is useful for forward references inside dataclass methods.

Imports the hashing library.
Used to compute a stable, compact ID for each context string.

Allows parsing JSON strings and writing JSON objects.
The raw dataset may store question_answer_pairs as JSON text, so this is necessary.

Used to read environment variables like HF_DATASET, TESTSET_SIZE, etc.

Used to shuffle records before sampling.
Helps produce a reproducible sample when seeded.

Brings in the dataclass decorator.
Used to define config objects with clearly named fields.

Used to manage file paths cleanly, especially for output JSONL files.

Imports Hugging Face datasets library.
Loads the external dataset from the Hub.

Loads values from a local .env file into the environment.
Makes scripts configurable without hardcoding secrets or local settings.
2) Configuration dataclass

Defines a configuration object using a dataclass.
frozen=True prevents accidental mutation after creation.

Declares the settings this script needs:
dataset: name of the source dataset
split: which dataset split to use (train, test, etc.)
size: how many unique contexts to sample
seed: random seed for reproducibility
path: output file path

A classmethod that creates a TestsetConfig instance from environment variables.

Loads variables from the repo’s .env file, if present.
This keeps local configuration outside the source code.

Creates and returns a TestsetConfig instance.

Reads HF_DATASET from the environment.
Defaults to the MedQuAD grouped QA dataset if not set.

Reads HF_SPLIT, defaulting to the train split.

Reads TESTSET_SIZE.
Converts it to an integer.
Defaults to 50.

Reads TESTSET_SEED.
Defaults to 42 for deterministic sampling.

Reads the output path from TESTSET_PATH.
Defaults to "src/data/testset.jsonl".
Wraps it in a Path object for cleaner file handling.
3) Builder class

Encapsulates all logic for loading, flattening, sampling, and writing the test set.

Stores the configuration inside the instance.
4) Context hashing

Defines a helper that takes a context string and returns a stable context ID.

Encodes the text as UTF-8.
Hashes it using SHA-1.
Converts to a hexadecimal string.
Keeps only the first 16 characters.
Why this matters:

Two identical contexts produce the same ID.
Used to deduplicate contexts while keeping the logic compact and deterministic.
The code intentionally only uses the first 16 chars, which is enough for uniqueness in this dataset size while staying compact.
5) Load dataset

Loads the source dataset from Hugging Face using the configured dataset name and split.
Returns the dataset object, ready to iterate through rows.
6) Flatten dataset into usable QA records

Converts raw dataset rows into a simpler list of question-answer records.
Returns a list of dictionaries, each representing one valid QA pair.

Initializes an empty list to store flattened records.

Loops through every row in the source dataset.

Gets the context text from the row.
If it is missing, substitutes an empty string.
strip() removes leading/trailing whitespace.

Pulls the question-answer list from the row.
This field is often stored as either a JSON string or a Python list.

Skips rows that do not have a usable context or pair list.
Protects against malformed data.

If the pairs are stored as a JSON string, parse it.
Otherwise, use the list as-is.

If the string is invalid JSON, skip the row.

Only accepts actual list data.
Rejects unexpected types.

Computes a hash for the context.
This is used to group all QA pairs belonging to the same context.

Loops through each question-answer item for that context.

Reads the question, defaulting to an empty string if missing.
Removes surrounding whitespace.

Reads the answer similarly.

Keeps only valid questions and answers.
Ignores empty or incomplete entries.

Adds one record to the output list with:
context_id: shared for all QA pairs from the same context
question
answer
context

Returns the complete flattened list of valid Q/A records.
7) Sampling unique contexts

Selects a subset of the flattened records while ensuring each context only appears once.

Creates a local random number generator with a fixed seed.
This ensures the same run produces the same sample.

Copies the records list so the original data stays untouched.

Randomizes the order of records.

Keeps track of context IDs already selected.
This guarantees uniqueness by context.

Stores the selected records.

Iterates over the shuffled records.

If this context has already been chosen, skip it.
Ensures only one record per context.

Marks this context as selected.

Adds the record to the chosen set.

Stops once the target number of unique contexts has been selected.

This checks for a failure case.
If the dataset does not contain enough unique contexts, the script stops with a clear error.

Returns the final sample.
8) Writing the output JSONL file

Writes the selected records to disk as newline-delimited JSON.

Creates the parent directory if it doesn’t exist.
Example: create src/data if missing.

Opens the target file in write mode using UTF-8 encoding.

Iterates over each selected record with a 1-based index.

Converts each record to a JSON object.
Adds an id field like:
q001
q002
Uses **rec to merge the existing fields (context_id, question, etc.) into the JSON object.
ensure_ascii=False preserves non-ASCII characters.
Adds a newline after each JSON object so the file is JSON Lines format.
9) Main execution flow

Runs the full pipeline from dataset loading to output writing.

Retrieves the loaded dataset from the configured source.

Converts the dataset rows into valid QA records.

Selects a fixed-size sample of unique contexts.

Writes the results to JSONL.

Prints a summary of the pipeline:
total source rows
number of valid QA records
number of chosen records
destination path
random seed used
10) Script entry point

Ensures the script only runs when executed directly.
Calls:
TestsetConfig.from_env() to read local settings
TestsetBuilder(...) to create the builder
.run() to execute the full workflow
