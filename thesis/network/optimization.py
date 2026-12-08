from datetime import datetime

import numpy as np
import tensorflow as tf

try:    # the same line search used by scipy.optimize.minimize(method='BFGS')
    from scipy.optimize._optimize import _line_search_wolfe12, _LineSearchError
except ImportError:  # older scipy
    from scipy.optimize.optimize import _line_search_wolfe12, _LineSearchError


class EarlyStop(Exception):
    pass


class OptimizationProblem():
    """
    Class representing an optimization problem.

    The weights with the lowest validation loss (checked every 10 epochs) are kept in memory:
    call restore_best() before saving. With patience > 0, a phase stops when the validation loss
    has not improved for `patience` epochs.
    """
    def __init__(self, variables, loss_train, loss_valid, patience=0):
        """
        Parameters
        ----------
        variables
            List of trainable variables.
        loss_train
            Callable returning the loss function on the training dataset.
        loss_valid
            Callable returning the loss function on the validation dataset.
        patience
            Epochs without improvement of the validation loss before a phase stops (0 = never).
        """
        self.variables = variables if isinstance(variables, (list, tuple)) else [variables]
        self.loss_train = loss_train
        self.loss_valid = loss_valid
        self.patience = patience
        self.stitcher = VariablesStitcher(self.variables)

        self.compile()

        self.iteration = 0
        self.iterations_history = list()
        self.loss_train_history = list()
        self.loss_valid_history = list()
        self.best_loss_valid = np.inf
        self.best_iteration = 0
        self.best_params = None
        self.extra_log = None          # optional function returning text, printed every 100 epochs (train.py: inner fit)
        self.iteration_callback()

    def compile(self):
        self.ag_train_loss = tf.function(self.loss_train)
        self.ag_train_grad = tf.function(self.compute_gradient)
        self.ag_train_loss_grad = tf.function(lambda params: self.get_gradient_and_loss(params_1d = params))
        self.ag_valid_loss = tf.function(self.loss_valid)

        print('Tracing functions with autograph...')
        self.ag_train_loss()
        self.ag_train_grad()
        self.ag_train_loss_grad(self.stitcher.stitch(self.variables).numpy())
        self.ag_valid_loss()
        print('Tracing completed.')
        
    def get_gradient_and_loss(self, params_1d):
        self.stitcher.update_variables(params_1d)
        # Let the tape automatically watch accessed variables to avoid
        # problems with different Variable wrappers when calling `watch`.
        with tf.GradientTape(watch_accessed_variables = True) as tape:
            loss_value = self.loss_train()
        grads = self.stitcher.stitch(tape.gradient(loss_value, self.variables, unconnected_gradients = tf.UnconnectedGradients.ZERO))
        return loss_value, grads
        
    def ag_train_loss_grad_numpy(self, params_1d):
        loss, grad = self.ag_train_loss_grad(params_1d)
        return loss.numpy(), grad.numpy()
        
    def compute_gradient(self):
        # Use automatic watching of variables during gradient computation.
        with tf.GradientTape(watch_accessed_variables = True) as tape:
            loss_value = self.loss_train()
        return tape.gradient(loss_value, self.variables, unconnected_gradients = tf.UnconnectedGradients.ZERO)

    def iteration_callback(self, loss_train=None):
        """loss_train: training loss at the current weights, if already known (saves one forward pass)."""
        if self.iteration % 10 == 0:
            self.iterations_history.append(self.iteration)
            self.loss_train_history.append(float(self.ag_train_loss() if loss_train is None else loss_train))
            self.loss_valid_history.append(float(self.ag_valid_loss()))
            if self.loss_valid_history[-1] < self.best_loss_valid:
                self.best_loss_valid = self.loss_valid_history[-1]
                self.best_iteration = self.iteration
                self.best_params = self.stitcher.stitch(self.variables).numpy()
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            print('[%s] epoch% 5d   -   training loss: %1.3e   -   validation loss %1.3e%s' %
                  (timestamp, self.iteration, self.loss_train_history[-1], self.loss_valid_history[-1],
                   '  *' if self.best_iteration == self.iteration else ''))
            if self.extra_log is not None and self.iteration % 100 == 0:
                print(self.extra_log())
        self.iteration += 1
        if self.patience and self.iteration - self.best_iteration > self.patience:
            raise EarlyStop()

    def restore_best(self):
        """Puts back the weights with the lowest validation loss."""
        if self.best_params is not None:
            self.stitcher.update_variables(self.best_params)
            print('restored the weights of epoch %d (validation loss %1.3e)' % (self.best_iteration, self.best_loss_valid))
        
    def optimize_keras(self, num_epochs, optimizer):
        try:
            for _ in range(num_epochs):
                optimizer.apply_gradients(zip(self.ag_train_grad(), self.variables))
                self.iteration_callback()
        except EarlyStop:
            print('early stop: no improvement of the validation loss for %d epochs' % self.patience)
        
    def optimize_BFGS(self, num_epochs):
        """
        Same algorithm and line search as scipy.optimize.minimize(method='BFGS', gtol=1e-100), but the
        inverse Hessian is updated with rank-2 products, O(n^2), instead of scipy's two dense n x n
        matrix products, O(n^3). With ~4500 weights the scipy update alone took ~5 s per iteration.
        """
        cache = {}
        def fun_grad(x):
            if cache.get('x') is None or not np.array_equal(cache['x'], x):
                f, g = self.ag_train_loss_grad_numpy(x)
                cache.update(x=np.array(x, copy=True), f=f, g=g)
            return cache['f'], cache['g']
        f = lambda x: fun_grad(x)[0]
        fprime = lambda x: fun_grad(x)[1]

        xk = self.stitcher.stitch(self.variables).numpy()
        old_fval, gfk = fun_grad(xk)
        old_old_fval = old_fval + np.linalg.norm(gfk) / 2
        H = np.eye(len(xk))
        try:
            for _ in range(num_epochs):
                pk = -H @ gfk
                try:
                    alpha_k, _, _, old_fval, old_old_fval, gfkp1 = _line_search_wolfe12(
                        f, fprime, xk, pk, gfk, old_fval, old_old_fval, amin=1e-100, amax=1e100, c1=1e-4, c2=0.9)
                except _LineSearchError:
                    print('BFGS: the line search found no better point, stopping')
                    break
                sk = alpha_k * pk
                xk = xk + sk
                if gfkp1 is None:
                    gfkp1 = fprime(xk)
                yk = gfkp1 - gfk
                gfk = gfkp1

                self.stitcher.update_variables(xk)   # the line search may have left the weights at a trial point
                self.iteration_callback(loss_train=old_fval)
                if not np.isfinite(old_fval) or alpha_k * np.linalg.norm(pk) <= 0:
                    break

                rhok_inv = yk @ sk
                rhok = 1000.0 if rhok_inv == 0 else 1.0 / rhok_inv
                # H <- (I - rho s y^T) H (I - rho y s^T) + rho s s^T, expanded
                Hy = H @ yk
                H += (rhok * rhok * (yk @ Hy) + rhok) * np.outer(sk, sk) - rhok * (np.outer(Hy, sk) + np.outer(sk, Hy))
        except EarlyStop:
            print('early stop: no improvement of the validation loss for %d epochs' % self.patience)

class VariablesStitcher:
    """
    Helper class to reshape a list of tf.Variable's into a 1D tf.Tensor/np.array and vice versa.
    """
    def __init__(self, variables):

        self.variables = variables

        # obtain the shapes of the variables
        self.shapes = tf.shape_n(self.variables)
        self.n_tensors = len(self.shapes)

        count = 0
        self.idx = [] # stitch indices
        part = [] # partition indices

        for i, shape in enumerate(self.shapes):
            n = np.prod(shape)
            self.idx.append(tf.reshape(tf.range(count, count+n, dtype=tf.int32), shape))
            part.extend([i]*n)
            count += n

        self.__num_variables = count

        self.part = tf.constant(part)

    @property
    def num_variables(self):
        return self.__num_variables

    def update_variables(self, params_1d):
        params = tf.dynamic_partition(params_1d, self.part, self.n_tensors)
        for i, (shape, param) in enumerate(zip(self.shapes, params)):
            self.variables[i].assign(tf.reshape(param, shape))

    def reverse_stitch(self, params_1d):
        params = tf.dynamic_partition(params_1d, self.part, self.n_tensors)
        return [tf.reshape(param, shape) for i, (shape, param) in enumerate(zip(self.shapes, params))]

    def stitch(self, v = None):
        return tf.dynamic_stitch(self.idx, self.variables if v is None else v)