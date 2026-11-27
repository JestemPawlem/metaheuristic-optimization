#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <print>
#include <utility>
#include <vector>

#include "optimization_types.h"
#include "optimizers/optimizer.h"
#include "problems/optimization_problem.h"


template <std::size_t Dim>
std::vector<optimization_result<Dim>> run_experiment(
    std::size_t n_runs,
    const optimization_problem<Dim>& problem,
    const std::function<std::unique_ptr<optimizer<Dim>>(const optimization_problem<Dim>&)>& optimizer_factory,
    bool verbose)
{
    std::vector<optimization_result<Dim>> results;
    results.reserve(n_runs);

    auto on_iteration = [verbose](const iteration_data<Dim>& d)
        {
            if (!verbose)
                return;

            std::print("Iter: {:3} | Fitness: {:12.4f} | Params: [", d.iteration, d.best_fitness);
            for (std::size_t i{}; i < Dim; ++i)
                std::print("{}{:.4f}", (i > 0 ? ", " : ""), d.best_parameters[i]);
            std::println("]");
        };

    if (!verbose)
        std::println("Starting {} optimization runs...", n_runs);

    for (std::size_t run{}; run < n_runs; ++run)
    {
        if (!verbose)
            std::println("\n--- Run {} / {} ---", run + 1, n_runs);

        auto opt = optimizer_factory(problem);
        optimization_result<Dim> result = opt->optimize(on_iteration);
        result.metrics = problem.compute_metrics(result.best_parameters);
        results.push_back(std::move(result));
    }

    return results;
}