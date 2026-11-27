#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>

#include "config.h"
#include "optimizers/aco.h"
#include "optimizers/aoa.h"
#include "optimizers/cs.h"
#include "optimizers/gwo.h"
#include "optimizers/optimizer.h"
#include "optimizers/pso.h"
#include "optimizers/rcga.h"
#include "optimizers/sca.h"
#include "problems/optimization_problem.h"


template <std::size_t Dim>
class optimizer_factory
{
public:
    using factory_fn = std::function<std::unique_ptr<optimizer<Dim>>(const optimization_problem<Dim>&)>;

    static factory_fn create(const config& cfg)
    {
        const std::string algorithm = cfg.get_string("algorithm", "pso");
        const std::size_t n_solutions = cfg.get("n_solutions", 20uz);
        const std::size_t n_iterations = cfg.get("n_iterations", 80uz);

        if (algorithm == "aco")
        {
            using aco = ant_colony_optimization<Dim>;
            typename aco::parameters params
            {
                .n_solutions = n_solutions,
                .n_iterations = n_iterations,
                .locality = cfg.get("aco.locality", 0.3f),
                .evaporation = cfg.get("aco.evaporation", 0.85f)
            };

            return [params](const optimization_problem<Dim>& problem) {
                return std::make_unique<aco>(problem, params);
                };
        }

        if (algorithm == "aoa")
        {
            using aoa = archimedes_optimization_algorithm<Dim>;
            typename aoa::parameters params
            {
                .n_solutions = n_solutions,
                .n_iterations = n_iterations,
                .c1 = cfg.get("aoa.c1", 2.0f),
                .c2 = cfg.get("aoa.c2", 6.0f),
                .c3 = cfg.get("aoa.c3", 2.0f),
                .c4 = cfg.get("aoa.c4", 0.5f)
            };

            return [params](const optimization_problem<Dim>& problem) {
                return std::make_unique<aoa>(problem, params);
                };
        }

        if (algorithm == "cs")
        {
            const std::size_t cs_iterations = cfg.get<std::size_t>("n_iterations", 60);
            const float pa = cfg.get<float>("cs.pa", 0.25f);

            return [n_solutions, cs_iterations, pa](
                const optimization_problem<Dim>& problem) {
                    return std::make_unique<cuckoo_search<Dim>>(
                        problem, n_solutions, cs_iterations, pa
                    );
                };
        }

        if (algorithm == "gwo")
        {
            return [n_solutions, n_iterations](
                const optimization_problem<Dim>& problem) {
                    return std::make_unique<grey_wolf_optimizer<Dim>>(
                        problem, n_solutions, n_iterations
                    );
                };
        }

        if (algorithm == "pso")
        {
            const float inertia = cfg.get<float>("pso.inertia", 0.7f);
            const float c1 = cfg.get<float>("pso.c1", 1.5f);
            const float c2 = cfg.get<float>("pso.c2", 1.5f);

            return [n_solutions, n_iterations, inertia, c1, c2](
                const optimization_problem<Dim>& problem) {
                    return std::make_unique<particle_swarm_optimization<Dim>>(
                        problem, n_solutions, n_iterations, inertia, c1, c2
                    );
                };
        }

        if (algorithm == "rcga")
        {
            const float crossover_rate = cfg.get<float>("rcga.crossover_rate", 0.8f);
            const float mutation_rate = cfg.get<float>("rcga.mutation_rate", 0.3f);

            return [n_solutions, n_iterations, crossover_rate, mutation_rate](
                const optimization_problem<Dim>& problem) {
                    return std::make_unique<real_coded_genetic_algorithm<Dim>>(
                        problem, n_solutions, n_iterations, crossover_rate, mutation_rate
                    );
                };
        }

        if (algorithm == "sca")
        {
            using sca = sine_cosine_algorithm<Dim>;
            typename sca::parameters params
            {
                .n_solutions = n_solutions,
                .n_iterations = n_iterations,
                .a = cfg.get("sca.a", 2.0f),
                .r3_max = cfg.get("sca.r3_max", 2.0f)
            };

            return [params](const optimization_problem<Dim>& problem) {
                return std::make_unique<sca>(problem, params);
                };
        }

        throw std::invalid_argument(std::string("Unknown algorithm: ") + std::string(algorithm));
    }
};