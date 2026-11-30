import os
import multiprocessing as mp
import numpy as np
import pandas as pd
import pyemu
def main():

    try:
       os.remove(r'ss_obs.csv')
    except Exception as e:
       print(r'error removing tmp file:ss_obs.csv')
    try:
       os.remove(r'zone_max_alt.csv')
    except Exception as e:
       print(r'error removing tmp file:zone_max_alt.csv')
    try:
       os.remove(r'zone_wt_drawdown.csv')
    except Exception as e:
       print(r'error removing tmp file:zone_wt_drawdown.csv')
    try:
       os.remove(r'zone_wt_ratio.csv')
    except Exception as e:
       print(r'error removing tmp file:zone_wt_ratio.csv')
    pyemu.helpers.apply_list_and_array_pars(arr_par_file='mult2model_info.csv',chunk_len=50)
    pyemu.os_utils.run(r'/home/mos105/envs/pitlakes/bin/python clean_outputs.py')

    pyemu.os_utils.run(r'/home/mos105/envs/pitlakes/bin/python Tropical_steadystate_new_AInew.py')

    pyemu.os_utils.run(r'/home/mos105/envs/pitlakes/bin/python add_row_index.py')

    pyemu.os_utils.run(r'/home/mos105/envs/pitlakes/bin/python Tropical_Dewatering_new.py')

    pyemu.os_utils.run(r'/home/mos105/envs/pitlakes/bin/python tropical_dyn_old.py')

    pyemu.os_utils.run(r'/home/mos105/envs/pitlakes/bin/python postprocessing_woTracer.py')


if __name__ == '__main__':
    mp.freeze_support()
    main()

