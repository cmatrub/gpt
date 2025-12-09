import marimo

__generated_with = "0.18.3"
app = marimo.App()


@app.cell
def _():
    import math
    from collections.abc import Generator

    def fact(n:int)->Generator[str, None, str]:
        print("Initializing the generator")
        for i in range(n):
            yield math.factorial(i)
        return 'done'

    f = fact(5)
    return f, fact, math


@app.cell
def _(fact):
    f = fact(5)
    print(f)
    return (f,)


@app.cell
def _(f):
    next(f)
    return


@app.cell
def _():
    for i in range(1):
        print(i)
    return


@app.cell
def _():
    from collections.abc import Iterator
    def fib(n:int) -> Iterator:
        fib_0 = 1
        yield fib_0
        fib_1 = 1
        yield fib_1
        for _ in range(n):
            fib_0, fib_1 = fib_1, fib_0 + fib_1
            yield fib_1

    return (fib,)


@app.cell
def _(fib):
    fib_gen = fib(10)
    return (fib_gen,)


@app.cell
def _(fib_gen):
    for num in fib_gen:
        print(num)
    return


@app.cell
def _(math):
    from numpy.typing import NDArray
    import numpy as np
    def pascal(n:int)->NDArray[np.float32]:
        p = np.empty((n, n), dtype=float)
        for i in range(n):
            for j in range(n):
                p[i,j] = math.comb(i+j, i)
        return p


    return np, pascal


@app.cell
def _(pascal):
    p = pascal(4)
    print(p)
    return (p,)


@app.cell
def _(np, p):
    np.linalg.inv(p)
    return


@app.cell
def _():
    import torch
    a = torch.tensor([1, 2, 3])
    b = torch.tensor([7,8,9])
    torch.stack((a,b),-1)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
