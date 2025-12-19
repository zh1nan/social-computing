# -*- coding: utf-8 -*-
from stage1_build_agg_db import build_agg_db
from stage2_export_user_vectors import export_user_vectors

def main():
    build_agg_db()
    export_user_vectors()

if __name__ == "__main__":
    main()
