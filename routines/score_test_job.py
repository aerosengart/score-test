#!/usr/bin/env python3

"""
Run (one- AND two-sided) score test based on a negative binomial GLMM on a list of anchor S(A)TC tables. Output per anchor is a .json file in the specified output directory with the following structure:

- test (quantities related to the test itself)
    - score_val: component(s) of score corresponding to the random effect(s) variance component(s)
    - scale_val: value used to scale the score and the information (equal to the 2-norm of the score vector)
    - schur_inv: inverse schur complement of variance of the component(s) of the score corresponding to the random effect(s) variance component(s)
    - inf_val: solution to the quadratic cone program used to construct the one-sided test statistic
    - one_side: one-sided score test statistic
    - one_side_p: one-sided score test p-value (based on chi-bar-squared distribution)
    - two_side: two-sided score test statistic
    - two_side_p: two-sided score test p-value (based on chi-squared distribution)
- model (quantities related to the model/data used in the test)
    - fx_effs: estimated fixed effects coefficients
    - disp: estimated target-specific negative binomial dispersion parameters
"""

import subprocess
import jsonargparse
import yaml
import json
import logging
import os
import sys
import time

import pandas    as pd
import polars    as pl
import jax.numpy as jnp
import numpy as np

from tqdm        import tqdm

sys.path.append('/scratch/group/p.mth240028.000/score-test/score-test')
from stat_module import score, info, helpers

from data_module.dispatch  import data_types
from data_module.helpers   import process_bin, process_bins, extract_satc_from_bin
from model_module.dispatch import model_types


def anchor_logger(logger_name, level = logging.DEBUG):
    logger = logging.getLogger(logger_name)
    logger.setLevel(level)
    format_string = ("%(asctime)s — %(levelname)s — %(message)s")
    log_format = logging.Formatter(format_string)
    # Creating and adding the console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(log_format)
    logger.addHandler(console_handler)
    # Creating and adding the file handler
    file_handler = logging.FileHandler(logger_name, mode = 'w')
    file_handler.setFormatter(log_format)
    logger.addHandler(file_handler)
    return logger

def main():
    ## create an argument parser and add options
    parser = jsonargparse.ArgumentParser()
    parser.add_argument('--cfg', action = jsonargparse.ActionConfigFile)
    parser.add_argument('--d_config', 
                        help = 'Path to data config file.', 
                        dest = 'd_config',
                        type = jsonargparse.typing.Path)
    parser.add_argument('--m_config', 
                        help = 'Path to model config file.', 
                        dest = 'm_config',
                        type = jsonargparse.typing.Path)
    parser.add_argument('--anchor_list',
                        help = 'Anchor list file.',
                        type = str,
                        dest = 'anch_list')
    parser.add_argument('--output',
                        help = 'Output directory.',
                        type = str,
                        dest = 'out_dir')
    parser.add_argument('--start_idx',
                        help = 'Starting anchor index.',
                        type = int,
                        dest = 'start_idx')
    parser.add_argument('--end_idx',
                        help = 'Ending anchor index.',
                        type = int,
                        dest = 'end_idx')
    args = parser.parse_args()

    ## same data and model configuration files so can load just one time
    with open(args.d_config, 'r') as file:
        d_dict = yaml.safe_load(file)
    with open(args.m_config, 'r') as file:
        m_dict = yaml.safe_load(file)

    ## check if save path exists just one time
    out_dir_succ = os.path.join(args.out_dir, 'success')
    out_dir_unst = os.path.join(args.out_dir, 'unstable')
    out_dir_fail = os.path.join(args.out_dir, 'failure')
    final_succ = os.path.join(m_dict['out_dir'], 'success')
    final_unst = os.path.join(m_dict['out_dir'], 'unstable')
    final_fail = os.path.join(m_dict['out_dir'], 'failure')
    table_dir = os.path.join(args.out_dir, 'anchor_tables')

    if not os.path.isdir(out_dir_succ):
        os.makedirs(out_dir_succ, exist_ok = True)
    if not os.path.isdir(out_dir_unst):
        os.makedirs(out_dir_unst, exist_ok = True)
    if not os.path.isdir(out_dir_fail):
        os.makedirs(out_dir_fail, exist_ok = True)
    if not os.path.isdir(final_succ):
        os.makedirs(final_succ, exist_ok = True)
    if not os.path.isdir(final_unst):
        os.makedirs(final_unst, exist_ok = True)
    if not os.path.isdir(final_fail):
        os.makedirs(final_fail, exist_ok = True)
    if not os.path.isdir(table_dir):
        os.makedirs(table_dir, exist_ok = True)

    anch_subset = pl.read_csv(args.anch_list, skip_rows = args.start_idx + 1, n_rows = args.end_idx - args.start_idx, has_header = False, separator= ',', new_columns = ['anchor', 'bin', 'first_idx', 'last_idx'])
    print(f'Anchor {args.start_idx} to {args.end_idx}\n')

    ## make sure bin.satc are dumped as text
    unique_bins = list(anch_subset['bin'].unique())
    process_bins(d_dict, unique_bins)

    ## loop over rows in anchor subset polars df for this job
    for idx in range(anch_subset.shape[0]):
        j = idx + args.start_idx
        row = anch_subset.row(idx, named = True)
        anchor = row['anchor']
        bin_idx = row['bin']
        start_idx = row['first_idx']
        nrow = row['last_idx'] - start_idx + 1 ## +1 to correct 0-indexing

        ## anchor output file
        anchor_succ = os.path.join(out_dir_succ, f'{j}_{anchor}.json')
        anchor_unst = os.path.join(out_dir_unst, f'{j}_{anchor}.json')
        anchor_fail = os.path.join(out_dir_fail, f'{j}_{anchor}.json')
        anchor_log  = os.path.join(out_dir_fail, f'{j}_{anchor}.log')

        ## new logger for anchor
        ## anchor score test was already run
        if os.path.isfile(os.path.join(final_succ, f'{j}_{anchor}.json')) \
            or os.path.isfile(os.path.join(final_unst, f'{j}_{anchor}.json')): 
            print(f'Anchor {anchor} already run. Skipping')
            continue
        
        logger = anchor_logger(anchor_log)

        ## get anchor table data --- drop anchor column
        anch_table_data = extract_satc_from_bin(d_dict, bin_idx, start_idx, nrow)
        anch_table_data = anch_table_data.drop('anchor')

        unique_targs0 = len(anch_table_data.get_column('target').unique())
        unique_samps0 = len(anch_table_data.get_column('sample').unique())
        logger.info('Raw anchor table has %s unique targets and %s unique samples', unique_targs0, unique_samps0)

        anch_table_data = anch_table_data.filter(
            pl.col('count').max().over('target') >= 10
        )

        ## skip anchor if table is too small
        unique_targs1 = len(anch_table_data.get_column('target').unique())
        unique_samps1 = len(anch_table_data.get_column('sample').unique())
        logger.info('Dropping %s targets with maximum row count < 10', unique_targs0 - unique_targs1)

        if unique_targs1 < 30 or unique_samps1 < 200:
            logger.warning('Skipping anchor due to insufficient data (only %s unique targets and %s unique samples)', unique_targs1, unique_samps1)
            continue

        logger.info('Filtered anchor table has %s unique targets and %s unique samples', unique_targs1, unique_samps1)

        ## write table to file
        anch_tab_path = os.path.join(table_dir, f'{anchor}.txt')
        anch_table_data.write_csv(anch_tab_path, separator = '\t', include_header = False)

        try: 
            t_orig = time.time()
            t0 = time.time()
            ## instantiate data and model
            data = data_types[d_dict['outcome']](d_dict, anchor, table_dir)
            q = data.z_arr.shape[-1]
            logger.info('Instantiated data object')

            ## try to fit model
            try:
                model = model_types[m_dict['outcome']](m_dict, data)
            except:
                logger.error('Failed to instantiate model object')
                continue
            logger.info('Instantiated model object')
            ## successful model fit -> into json
            model_info = {
                'n_samps': model.data.n_samps,
                'n_targs': model.data.n_targs,
                'q': q,
                'x_dims': model.data.x_arr.shape,
                'z_dims': model.data.z_arr.shape,
                'fx_effs_dims': model.fx_effs_arr.shape,
                'min_fx_effs': np.min(model.fx_effs_arr, axis = 0).tolist(), 
                'max_fx_effs': np.max(model.fx_effs_arr, axis = 0).tolist(),
                'med_fx_effs': np.median(model.fx_effs_arr, axis = 0).tolist(),
                'min_disp': np.min(model.disp_arr, axis = 0).tolist(),
                'max_disp': np.max(model.disp_arr, axis = 0).tolist(),
                'med_disp': np.median(model.disp_arr, axis = 0).tolist(),
                'clip_disp':
                    {
                        'n_clipped': int(np.sum(model.raw_disp_arr != model.disp_arr)),
                        'n_pilot_fail': model.n_targs_pilot_fail,
                        'n_empty_clip_range': model.n_targs_bad_candid
                    }
            }
            ## record time
            t1 = time.time()
            time_info = {
                'model_fit': t1 - t0
            }
            t0 = t1

            ## start anchor diagonostic .json 
            anchor_json = {
                'timing': time_info, 
                'model': model_info
            }
            ## try to compute score 
            try:
                ## compute score
                score_val, scale_val = score.compute_score_eff(
                    model, 
                    scale = model.scale
                )
            except Exception as err:
                logger.error('Failed to compute efficient score. Error: %s', err)
                anchor_fail['failure'] = 'efficient score'
                with open(anchor_fail, 'w') as file:
                    json.dump(anchor_json, file, indent = 4)
                continue
            ## update diagnostic .json
            logger.info('Computed efficient score')
            test_info = {
                'score_val': score_val.tolist(), 
                'scale_val': float(scale_val)
            }
            anchor_json['test']   = test_info
            t1 = time.time()
            time_info['score'] = t1 - t0
            t0 = t1
            anchor_json['timing'] = time_info

            ## try to compute information components
            try:
                info_mat, summary = info.compute_info_eff(model, scale_val)
                info_inv = np.linalg.pinv(info_mat)
            except Exception as err:
                logger.error('Failed to compute efficient information. Error: %s', err)
                anchor_fail['failure'] = 'efficient information'
                ## write .json for diagnostics
                with open(anchor_log, 'w') as file:
                    json.dump(anchor_json, file, indent = 4)
                continue
            ## update diagonostic .json
            logger.info('Computed efficient information')
            test_info['info_inv'] = info_inv.tolist()
            test_info['info_disp_disp'] = summary
            anchor_json['test'] = test_info
            t1 = time.time()
            time_info['information'] = t1 - t0
            t0 = t1
            anchor_json['timing'] = time_info

            ## try to find infimum
            try:
                inf_val = helpers.compute_infimum(
                    score     = score_val,
                    info_inv  = info_inv, 
                    test_p    = 0,
                    q         = q
                )
            except Exception as err:
                logger.error('Failed to complete infimum program. Error: %s', err)
                anchor_fail['failure'] = 'infimum program'
                ## write .json for diagnostics
                with open(anchor_log, 'w') as file:
                    json.dump(anchor_json, file, indent = 4)
                continue
            ## update diagnostic .json
            logger.info('Completed infimum program')
            test_info['inf_val'] = np.squeeze(inf_val).tolist()
            anchor_json['test'] = test_info
            t1 = time.time()
            time_info['inf_program'] = t1 - t0
            t0 = t1
            anchor_json['timing'] = time_info

            ## compute stat
            if q == 1:
                stat = score_val**2 * info_inv
            else:
                stat = np.matmul(
                    np.matmul(np.transpose(score_val), info_inv), score_val
                )
            ## try to compute two-sided stat
            try:
                two_sided_stat = float(np.squeeze(stat))
            except Exception as err:
                logger.error('Failed to compute two-sided test statistic. Error: %s', err)
                anchor_fail['failure'] = 'two-sided test statistic'
                ## write .json for diagnostics
                with open(anchor_log, 'w') as file:
                    json.dump(anchor_json, file, indent = 4)
                continue
            ## update diagnostic .json
            logger.info('Compute two-sided test statistic')
            test_info['two_side'] = two_sided_stat
            anchor_json['test'] = test_info
            t1 = time.time()
            time_info['two_side'] = t1 - t0
            t0 = t1
            anchor_json['timing'] = time_info

            ## try to compute one-sided stat
            try:
                one_sided_stat = float(np.squeeze(stat - inf_val))
            except Exception as err:
                logger.error('Failed to compute one-sided test statistic. Error: %s', err)
                anchor_fail['failure'] = 'one-sided test statistic'
                ## write .json for diagnostics
                with open(anchor_log, 'w') as file:
                    json.dump(anchor_json, file, indent = 4)
                continue
            ## update diagonostic .json
            logger.info('Computed one-sided test statistic')
            test_info['one_side'] = one_sided_stat
            anchor_json['test'] = test_info
            t1 = time.time()
            time_info['one_side'] = t1 - t0
            t0 = t1
            anchor_json['timing'] = time_info
            

            ## try to compute two-sided p-value
            try:
                two_sided_p = helpers.compute_score_test_p_val(two_sided_stat, False)
            except Exception as err:
                logger.error('Failed to compute two-sided p-value. Error: %s', err)
                anchor_fail['failure'] = 'two-sided p-value'
                ## write .json for diagnostics
                with open(anchor_log, 'w') as file:
                    json.dump(anchor_json, file, indent = 4)
                continue
            ## update diagnostic .json
            logger.info('Computed two-sided p-value')
            test_info['two_side_p'] = two_sided_p
            anchor_json['test'] = test_info
            t1 = time.time()
            time_info['two_side_p'] = t1 - t0
            t0 = t1
            anchor_json['timing'] = time_info

            ## try to compute one-sided p-value
            try:
                one_sided_p = helpers.compute_score_test_p_val(one_sided_stat, True)
            except Exception as err:
                logger.error('Failed to compute one-sided p-value. Error: %s', err)
                anchor_fail['failure'] = 'one-sided p-value'
                ## write .json for diagnostics
                with open(anchor_log, 'w') as file:
                    json.dump(anchor_json, file, indent = 4)
                continue
            ## update diagnostic .json
            logger.info('Computed one-sided p-value')
            test_info['one_side_p'] = one_sided_p
            anchor_json['test'] = test_info
            t1 = time.time()
            time_info['one_side_p'] = t1 - t0
            t0 = t1
            anchor_json['timing'] = time_info

            ## record total time
            t1 = time.time()
            time_info['total'] = t1 - t_orig
            anchor_json['timing'] = time_info
            
            ## write to file
            if np.max(abs(model.fx_effs_arr)) > 10000000:
                logger.info('Saving to unstable sub-directory due to extreme fixed effects estimates')
                ## unstable results
                with open(anchor_unst, 'w') as file:
                    json.dump(anchor_json, file, indent = 4)
            elif summary['convergence'] == 1:
                logger.info('Saving to unstable sub-directory due to failure to converge during dispersion information block computation')
                with open(anchor_unst, 'w') as file:
                    json.dump(anchor_json, file, indent = 4)
            elif summary['quad_vs_trunc'] == 1:
                logger.info('Saving to unstable sub-directory due to overwhelming quadrature error')
                with open(anchor_unst, 'w') as file:
                    json.dump(anchor_json, file, indent = 4)
            else:
                logger.info('Saving to success sub-directory')
                with open(anchor_succ, 'w') as file:
                    json.dump(anchor_json, file, indent = 4)
        except MemoryError as err:
            logger.error('Failed to instantiate data due to memory error. Error: %s', err)
        except TypeError as err:
            logger.error('Failed to instantiate data due to type error. Error: %s', err)
        except Exception as err:
            logger.error('Failed to instantiate data due to error. Error: %s', err)
        else:
            ## delete logging file if successfully run
            os.remove(anchor_log)

        if d_dict['clean_up']:
            subprocess.call(['rm', anch_tab_path])
        logger.info('#############################################')

if __name__ == "__main__":
    main()

