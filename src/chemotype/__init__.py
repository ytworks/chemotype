"""chemotype: scaffold clustering and similarity search over large SMILES catalogs."""

__version__ = "0.1.0"

# On-disk format revision. Bump when any persisted layout changes: it is part of every
# manifest, every resume state and every task record, so artifacts and unfinished work
# of another revision are never mixed with this one.
#   1  first release candidates
#   2  scan hit rows grouped by scaffold with row ranges in hit_index.arrow; Parquet
#      chunks verified by content; task records carry the format and their input hash
#   3  fingerprint rejections merged from chunk and shard spills at publication;
#      64-bit Arrow offsets for catalog scaffold keys and run key columns
FORMAT_VERSION = 3
