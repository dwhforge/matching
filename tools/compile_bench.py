#!/usr/bin/env python3
"""Compatibility wrapper for the no-sample intent benchmark."""
import argparse, os
from intent_bench import run

def main():
    p=argparse.ArgumentParser();p.add_argument('out');p.add_argument('--cli',default='target/release/matching-test-cli');p.add_argument('--reference',action='store_true');p.add_argument('--offline',action='store_true');a=p.parse_args()
    if a.offline:os.environ['COMPILE_OFFLINE']='1'
    os.environ['INTENT_REFERENCE']='1' if a.reference else '0'
    return run(a.out,a.cli)
if __name__=='__main__':raise SystemExit(main())
