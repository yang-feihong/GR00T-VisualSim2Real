"""Inventory all source door components; rooms.json is optional information."""
import os
os.environ.setdefault('PXR_WORK_THREAD_LIMIT','1')
os.environ.setdefault('USDC_USE_PREAD','1')
import argparse
from gr00t.rl.vlnverse_doors.inventory import inventory_scenes
p=argparse.ArgumentParser();p.add_argument('--index',required=True);p.add_argument('--output',required=True);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=1)
a=p.parse_args();inventory_scenes(a.index,a.output,a.rank,a.workers)
