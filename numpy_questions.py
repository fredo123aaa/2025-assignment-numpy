"""Assignment - using numpy and making a PR.

The goals of this assignment are:
    * Use numpy in practice with two easy exercises.
    * Use automated tools to validate the code (`pytest` and `flake8`)
    * Submit a Pull-Request on github to practice `git`.

The two functions below implement the exercises. The docstrings explain
the inputs, outputs and expected errors. To run the tests, use
`pytest test_numpy_questions.py` at the root of the repository.

We also ask to respect the pep8 convention: https://pep8.org.
This will be enforced with `flake8`. You can check that there is no flake8
errors by calling `flake8` at the root of the repo.
"""
import numpy as np


def max_index(X):
    """Return the index of the maximum in a numpy array.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        The input array.

    Returns
    -------
    (i, j) : tuple(int)
        The row and column index of the first maximum in row-major order.

    Raises
    ------
    ValueError
        If the input is not a numpy array, is not 2D, or is empty.
    """
    if not isinstance(X, np.ndarray) or X.ndim != 2 or X.size == 0:
        raise ValueError('X must be a nonempty 2D numpy array')
    return tuple(int(i) for i in np.unravel_index(np.argmax(X), X.shape))


def wallis_product(n_terms):
    """Implement the Wallis product to compute an approximation of pi.

    See:
    https://en.wikipedia.org/wiki/Wallis_product

    Parameters
    ----------
    n_terms : int
        Number of steps in the Wallis product. Note that `n_terms=0` will
        consider the product to be `1`.

    Returns
    -------
    pi : float
        The approximation of order `n_terms` of pi using the Wallis product.

    Raises
    ------
    TypeError
        If n_terms is not an integer.
    ValueError
        If n_terms is negative.
    """
    if not isinstance(n_terms, (int, np.integer)):
        raise TypeError('n_terms must be an integer')
    if n_terms < 0:
        raise ValueError('n_terms must be nonnegative')
    terms = np.arange(1, int(n_terms) + 1, dtype=np.float64)
    squares = (2 * terms) ** 2
    return float(2 * np.prod(squares / (squares - 1)))
