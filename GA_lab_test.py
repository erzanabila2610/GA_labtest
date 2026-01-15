import math
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple, Union, Optional

import numpy as np
import pandas as pd
import streamlit as st


# -------------------- Problem Definitions --------------------
@dataclass
class GAProblem:
    name: str
    chromosome_type: str  # 'bit'
    dim: int
    bounds: Optional[Tuple[float, float]]
    fitness_fn: Callable[[np.ndarray], float]


def make_onemax(dim: int) -> GAProblem:
    def fitness(x: np.ndarray) -> float:
        ones = np.sum(x)
        # Fitness peaks at 40 ones, max fitness = 80
        return 80.0 - abs(ones - 40)

    return GAProblem(
        name=f"OneMax Peak-40 ({dim} bits)",
        chromosome_type="bit",
        dim=dim,
        bounds=None,
        fitness_fn=fitness,
    )


# -------------------- GA Operators --------------------
def init_population(problem: GAProblem, pop_size: int, rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, 2, size=(pop_size, problem.dim), dtype=np.int8)


def tournament_selection(fitness: np.ndarray, k: int, rng: np.random.Generator) -> int:
    idxs = rng.integers(0, fitness.size, size=k)
    best = idxs[np.argmax(fitness[idxs])]
    return int(best)


def one_point_crossover(a: np.ndarray, b: np.ndarray, rng: np.random.Generator):
    if a.size <= 1:
        return a.copy(), b.copy()
    point = int(rng.integers(1, a.size))
    c1 = np.concatenate([a[:point], b[point:]])
    c2 = np.concatenate([b[:point], a[point:]])
    return c1, c2


def bit_mutation(x: np.ndarray, mut_rate: float, rng: np.random.Generator) -> np.ndarray:
    mask = rng.random(x.shape) < mut_rate
    y = x.copy()
    y[mask] = 1 - y[mask]
    return y


def evaluate(pop: np.ndarray, problem: GAProblem) -> np.ndarray:
    return np.array([problem.fitness_fn(ind) for ind in pop], dtype=float)


def run_ga(
    problem: GAProblem,
    pop_size: int,
    generations: int,
    crossover_rate: float,
    mutation_rate: float,
    tournament_k: int,
    elitism: int,
    seed: Optional[int],
    stream_live: bool = True,
):
    rng = np.random.default_rng(seed)
    pop = init_population(problem, pop_size, rng)
    fit = evaluate(pop, problem)

    chart_area = st.empty()
    best_area = st.empty()

    history_best, history_avg, history_worst = [], [], []

    for gen in range(generations):
        best_idx = int(np.argmax(fit))
        best_fit = float(fit[best_idx])
        avg_fit = float(np.mean(fit))
        worst_fit = float(np.min(fit))

        history_best.append(best_fit)
        history_avg.append(avg_fit)
        history_worst.append(worst_fit)

        if stream_live:
            df = pd.DataFrame({
                "Best": history_best,
                "Average": history_avg,
                "Worst": history_worst,
            })
            chart_area.line_chart(df)
            best_area.markdown(
                f"Generation {gen + 1}/{generations} — Best fitness: **{best_fit:.2f}**"
            )

        # Elitism
        E = max(0, min(elitism, pop_size))
        elite_idx = np.argpartition(fit, -E)[-E:] if E > 0 else np.array([], dtype=int)
        elites = pop[elite_idx].copy() if E > 0 else np.empty((0, pop.shape[1]))

        next_pop = []
        while len(next_pop) < pop_size - E:
            i1 = tournament_selection(fit, tournament_k, rng)
            i2 = tournament_selection(fit, tournament_k, rng)
            p1, p2 = pop[i1], pop[i2]

            if rng.random() < crossover_rate:
                c1, c2 = one_point_crossover(p1, p2, rng)
            else:
                c1, c2 = p1.copy(), p2.copy()

            c1 = bit_mutation(c1, mutation_rate, rng)
            c2 = bit_mutation(c2, mutation_rate, rng)

            next_pop.append(c1)
            if len(next_pop) < pop_size - E:
                next_pop.append(c2)

        pop = np.vstack([np.array(next_pop), elites]) if E > 0 else np.array(next_pop)
        fit = evaluate(pop, problem)

    best_idx = int(np.argmax(fit))
    best = pop[best_idx]
    best_fit = float(fit[best_idx])

    history = pd.DataFrame({
        "Best": history_best,
        "Average": history_avg,
        "Worst": history_worst
    })

    return best, best_fit, history, pop, fit


# -------------------- Streamlit UI --------------------
st.set_page_config(page_title="Genetic Algorithm Bit Pattern", page_icon="🧬", layout="wide")
st.title("Genetic Algorithm – Bit Pattern Generator")
st.caption("Fixed-parameter GA using predefined constraints")

# Fixed parameters (as required)
POP_SIZE = 300
CHROM_LENGTH = 80
GENERATIONS = 50

with st.sidebar:
    st.header("Fixed Parameters")
    st.write("Population Size:", POP_SIZE)
    st.write("Chromosome Length:", CHROM_LENGTH)
    st.write("Generations:", GENERATIONS)
    st.write("Fitness Peak:", "40 ones")
    st.write("Maximum Fitness:", 80)

    st.header("GA Settings")
    crossover_rate = st.slider("Crossover rate", 0.0, 1.0, 0.9, 0.05)
    mutation_rate = st.slider("Mutation rate (per gene)", 0.0, 1.0, 0.01, 0.005)
    tournament_k = st.slider("Tournament size", 2, 10, 3)
    elitism = st.slider("Elites per generation", 0, 20, 2)
    seed = st.number_input("Random seed", value=42)
    live = st.checkbox("Live chart while running", value=True)

problem = make_onemax(CHROM_LENGTH)

if st.button("Run Genetic Algorithm", type="primary"):
    best, best_fit, history, pop, fit = run_ga(
        problem=problem,
        pop_size=POP_SIZE,
        generations=GENERATIONS,
        crossover_rate=crossover_rate,
        mutation_rate=mutation_rate,
        tournament_k=tournament_k,
        elitism=elitism,
        seed=seed,
        stream_live=live,
    )

    st.subheader("Fitness Over Generations")
    st.line_chart(history)

    st.subheader("Best Bit Pattern Found")
    bitstring = ''.join(map(str, best.astype(int)))
    st.code(bitstring, language="text")
    st.write("Number of ones:", int(np.sum(best)))
    st.write("Best fitness achieved:", best_fit)
