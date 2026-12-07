"""Child class of `Model` for negative binomial responses."""

import jax.numpy       as jnp
import scipy.sparse    as sps
import numpy           as np

from model_module import model
from model_module import glmgampoi

class Model(model.Model):
    def __init__(self, config, data):
        ## initialize parent class
        super().__init__(config, data)

        ## set whether dispersion is allowed to be target-specific and/or fixed
        if isinstance(config['global_disp'], bool):
            if config['global_disp'] == True:
                self.estim_disp = 'global'
            else:
                self.estim_disp = True
        else:
            ## set dispersion to be some fixed value specific in config file
            ## reciprocal because of parametrization in glmGamPoi
            self.estim_disp = [1 / x for x in config['global_disp']]

        ## set relative error tolerance for dispersion information estimation
        self.rel_err_tol = float(config['rel_err_tol'])

        if 'clip_disp' in config:
            self.clip_disp = True
            ## set clipping bounds --- do this always but don't always clip
            self.set_disp_clip_bounds(float(config['clip_disp']['lb']), float(config['clip_disp']['detect_tol']), float(config['clip_disp']['fallback_offset']))
        else:
            self.clip_disp = False

        ## estimate the other parameters via maximum likelihood
        self.set_dist_params_estim()

    ## ---------------------------------------------------------------------- ##
    ## GETTERS/SETTERS                                                        ##
    ## ---------------------------------------------------------------------- ##
    def set_disp_arr(self, disp_arr):
        """Set negative binomial dispersion/scale parameter."""
        ## set unclipped version as well
        self.raw_disp_arr = disp_arr
        ## clip dispersion
        if self.clip_disp:
            self.disp_arr = np.clip(
                disp_arr, 
                a_min = self.disp_clip_lb,
                a_max = self.disp_clip_ub
            )
        else:
            self.disp_arr = disp_arr
        ## relative error bound only holds for iota <= 1 <-> gamma >= 1
        clip_disp = self.disp_arr
        use_quad = (clip_disp < 1.0) | (~np.isfinite(clip_disp))
        disp_expand = np.tile(clip_disp, (1, self.data.n_samps))
        rel_err_bound = ((12 + 7 / 2) * self.mu_arr**4 \
        + (41 / 3) * self.mu_arr**3 \
        + (5 / 2) * self.mu_arr**2) * (1 / disp_expand) 
        rel_err_bound += self.mu_arr**5 * (1 / disp_expand**2)
        rel_err_bound = np.expand_dims(np.sum(rel_err_bound, axis = 1), 1)
        rel_err_bound = rel_err_bound / np.expand_dims(np.sum(self.mu_arr**2 / 2, axis = 1), 1)
        ## use quadrature if anything is infinite or relative error is too large
        rel_err_bound[~np.isfinite(rel_err_bound)] = np.inf
        rel_err_bound[use_quad] = np.inf
        self.rel_err_bound = rel_err_bound
        self.n_targs_use_quad = np.sum(~np.isfinite(rel_err_bound))

    def set_dist_params_estim(self):
        """Compute the maximum likelihood estimate for the fixed effects and the negative binomial dispersion/scale parameters. Also compute the estimated means because there are adjustments made by glmGamPoi.

        ARGS:
            self
        RETURNS:
            None
        RAISES:
            None
        """
        if self.use_true:
            fx_effs  = self.data.fx_effs_arr
            disp_arr = self.data.disp_arr
            mu_arr   = self.data.compute_mu()
            # offsets  = self.data.offsets
            offsets  = np.zeros((self.data.n_samps,))
        else:
            fx_effs, disp_arr, offsets, mu_arr = glmgampoi.fit(model = self)
        self.set_fx_effs_arr(fx_effs)
        self.set_offsets(offsets)
        self.set_mu_arr(mu_arr)
        self.set_disp_arr(disp_arr)

    def set_disp_clip_bounds(self, lb, detect_tol, fallback_os):
        """Estimate and set the clipping range (disp_clip_lb, disp_clip_ub) for the dispersion parameter. 

        disp_clip_lb is explicitly set via the corresponding entry in the model configuration file. 

        disp_clip_ub is computed as the threshold at which the difference between Poisson/Negative Binomial are practically indistinguishable. it computed as the square root of the Poisson information scaled by the detection tolerance, `detect_tol`.
        
        if disp_clip_ub <= disp_clip_lb, then disp_clip_ub is updated to be disp_clip_lb + fallback offset from the configuration file. fallback offset should be large enough to cover all realistic values of gamma_i but not too large as to negate the numerical stability of the quadrature implementation in info_disp_disp. something around 1e2-1e3 should be fine.
    
        estimate standard errors rely on computing the means for each observation, which we do by running a "pilot fit" that is a Poisson GLM. if this fit fails (e.g. doesn't converge, has infinite estimates, etc.), then disp_clip_ub is updated to be disp_clip_lb + fallback offset as well.

        ARGS:
            lb          - positive float; clipping lower bound
            detect_tol  - positive float; upper bound detection tolerance
            fallback_os - positive float; fallback offset
        RETURNS:
            None
        RAISES:
            None
        """
        n_targs_pilot_fail = 0
        n_targs_bad_candid = 0
        if self.use_true:
            mu_arr = self.data.compute_mu()
        else:
            mu_arr = glmgampoi.estim_disp_clip(model = self)
        poi_info = np.sqrt(np.sum(mu_arr**2, axis = 1) / 2)
        candid_bound = np.expand_dims(poi_info * detect_tol, 1)
        pilot_fail = np.isnan(candid_bound) | np.isinf(candid_bound)
        bad_candids = (candid_bound <= lb)
        if pilot_fail.any():
            n_targs_pilot_fail = np.sum(pilot_fail)
            print(f'Pilot fit failed. Truncating {n_targs_pilot_fail} targets to upper bound = lower bound + fallback offset from configuration')
            candid_bound[pilot_fail] = fallback_os + lb
        if bad_candids.any():
            n_targs_bad_candid = np.sum(bad_candids)
            print(f'Empty clipping range. Truncating {n_targs_bad_candid} targets to upper bound = lower bound + fallback offset from configuration')
            candid_bound[bad_candids] = fallback_os + lb
        self.disp_clip_ub = candid_bound
        self.disp_clip_lb = lb * np.ones(self.disp_clip_ub.shape)
        self.n_targs_pilot_fail = int(n_targs_pilot_fail)
        self.n_targs_bad_candid = int(n_targs_bad_candid)
        

    ## ---------------------------------------------------------------------- ##
    ## COMPUTATIONS                                                           ##
    ## ---------------------------------------------------------------------- ##
    def compute_mu(self):
        """
        Compute mean array using class attributes.

        ARGS: None
        RAISES: None
        RETURNS: np.array (n_targs, n_samps)
        """
        return np.exp(self.compute_eta())

    def compute_resid(self) -> np.array:
        """
        Compute and return residual vector (y - mu) under H0.

        ARGS: None
        RAISES: None
        RETURNS: np.array (n_targs, n_samps)
        """
        ## (n_targs, n_samps)
        exp_val = self.compute_mu()
        exp_val_csc = sps.csc_array(exp_val)
        y_arr = self.data.construct_y()
        resid_arr = y_arr - exp_val_csc
        return np.array(resid_arr)

    def compute_g(self) -> np.array:
        """
        Compute and return the linear predictor values under H0.
        
        Computes g(mu) = eta = log(mu)

        ARGS:   None
        RAISES: None
        RETURNS: np.array (n_targs, n_samps)
        """
        return np.exp(self.compute_mu())

    def compute_g_prime(self) -> np.array:
        r"""
        Compute and return the array of first derivatives of linear predictor (:math:`g'(\mu_i)`) with respect to mean under H0.

        For the negative binomial case, this is 1 / mu_i.

        ARGS:   None
        RAISES: None
        RETURNS: np.array (n_targs, n_samps)
        """
        with np.errstate(divide = 'ignore', invalid = 'ignore'):
            g_prime = 1 / self.compute_mu()
        zero_mu = np.where(self.compute_mu() == 0)
        g_prime[zero_mu] = np.inf
        #g_prime = g_prime.at[zero_mu].set(np.inf)
        return g_prime


    def compute_g_prime_2(self) -> np.array:
        r"""
        Compute and return the diagonal array of second derivatives of linear predictor (:math:`g''(\mu_i)`) on main diagonal.

        For the negative binomial, this is -1 / mu_i^2.

        ARGS:   None
        RAISES: None
        RETURNS: np.array (n_targs, n_samps)
        """
        with np.errstate(divide = 'ignore', invalid = 'ignore'):
            g_prime_2 = -1 / self.compute_mu()**2 
        zero_mu = np.where(self.compute_mu() == 0)
        g_prime_2[zero_mu] = -np.inf
        #g_prime_2 = g_prime_2.at[zero_mu].set(-np.inf)
        return g_prime_2
    

    def compute_v(self) -> np.array:
        """
        Compute and return the diagonal array by concatenating the cluster-specific vectors of variances.

        For the negative binomial case, this is mu + mu^2 / disp_arr.

        ARGS: None
        RAISES: None
        RETURNS: np.array; diagonal array (n, k, 1)
        """
        mu_arr = self.compute_mu()
        prod = (1 / self.disp_arr) * mu_arr**2
        return mu_arr + prod


    def compute_v_prime(self) -> np.array:
        """
        Compute and return the diagonal array by concatenating the cluster-specific vectors of first derivatives of variances with respect to the means.

        For the negative binomial case, this is 1 + 2 * mu / disp_arr.

        ARGS: None
        RAISES: None
        RETURNS: np.array; diagonal array (n, k, 1)
        """        
        mu_arr = self.compute_mu()
        prod = (2 / self.disp_arr) * mu_arr
        return 1 + prod


    def compute_v_prime_2(self) -> np.array:
        """
        Compute and return the diagonal array by concatenating the cluster-specific vectors of second derivatives of variances with respect to the means under H0.

        For the negative binomial case, this is 2 / disp_arr.

        ARGS: None
        RAISES: None
        RETURNS: np.array; diagonal array (n, k, 1)
        """        
        return 2 / self.disp_arr

    
    ## ---------------------------------------------------------------------- ##
    ## INTERMEDIATE QUANTITIES                                                ##
    ##     have to overwrite to avoid numerical issues (divide by zero)       ##
    ## ---------------------------------------------------------------------- ##
    def compute_delta_inv_omega(self) -> np.array:
        """
        Compute and return the values of delta_i^{-1} * omega_i for negative binomial outcomes. This is:

        delta^2 / v(mu) * 1 / delta = delta / v(mu)

        ARGS:    None
        RETURNS: np.array (n_targs, n_samps)
        RAISES:  None
        """
        delta_inv = self.compute_mu()
        variances = self.compute_v()
        return delta_inv / variances
    
    def compute_omega(self) -> np.array:
        """
        Compute and return the omega_i values for negative binomial responses. This is:

        delta^2 / v(mu) = mu^2 / (mu + mu^2 / disp) = mu / (1 + mu / disp)

        ARGS:    None
        RETURNS: np.array (n_targs, n_samps)
        RAISES:  None
        """
        return self.compute_mu() / (1 + self.compute_mu() / self.disp_arr)

    def compute_epsilon(self) -> np.array:
        """
        Compute and return the epsilon_i values for negative binomial response. 
        ARGS:    None
        RETURNS: np.array (n_targs, n_samps)
        RAISES:  None
        """
        ## initial computations
        g_prime_vals   = self.compute_g_prime()
        g_prime_2_vals = self.compute_g_prime_2()
        v_vals         = self.compute_v()
        v_prime_vals   = self.compute_v_prime()
        ## compute epsilon_i values
        numer_vals = v_prime_vals * g_prime_vals + v_vals * g_prime_2_vals
        denom_vals = v_vals**2 * g_prime_vals**3
        return numer_vals / denom_vals


    def compute_xi(self) -> np.array:        
        """
        Compute and return the xi_i values for negative binomial responses. This is:

        omega + eps * (y - mu)

        ARGS:    None
        RETURNS: np.array (n_targs, n_samps)
        RAISES:  None
        """
        return self.compute_omega() + self.compute_epsilon() * self.compute_resid()
