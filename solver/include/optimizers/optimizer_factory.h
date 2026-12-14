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
#include "optimizers/gtoa.h"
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
        const std::size_t max_evaluations = cfg.get("max_evaluations", 1000uz);

        if (algorithm == "aco")
        {
            using aco = ant_colony_optimization<Dim>;
            typename aco::parameters params
            {
                .n_solutions = n_solutions,
                .locality = cfg.get("aco.locality", 0.3f),
                .evaporation = cfg.get("aco.evaporation", 0.85f)
            };

            return [max_evaluations, params](const optimization_problem<Dim>& problem) {
                return std::make_unique<aco>(problem, max_evaluations, params);
                };
        }

        if (algorithm == "aoa")
        {
            using aoa = archimedes_optimization_algorithm<Dim>;
            typename aoa::parameters params
            {
                .n_solutions = n_solutions,
                .c1 = cfg.get("aoa.c1", 2.0f),
                .c2 = cfg.get("aoa.c2", 6.0f),
                .c3 = cfg.get("aoa.c3", 2.0f),
                .c4 = cfg.get("aoa.c4", 0.5f)
            };

            return [max_evaluations, params](const optimization_problem<Dim>& problem) {
                return std::make_unique<aoa>(problem, max_evaluations, params);
                };
        }

        if (algorithm == "cs")
        {
            using cs = cuckoo_search<Dim>;
            typename cs::parameters params
            {
                .n_solutions = n_solutions,
                .pa = cfg.get("cs.pa", 0.25f)
            };

            return [max_evaluations, params](const optimization_problem<Dim>& problem) {
                return std::make_unique<cs>(problem, max_evaluations, params);
                };
        }

        if (algorithm == "gtoa")
        {
            using gtoa = group_teaching_optimization_algorithm<Dim>;
            typename gtoa::parameters params
            {
                .n_solutions = n_solutions
            };

            return [max_evaluations, params](const optimization_problem<Dim>& problem) {
                return std::make_unique<gtoa>(problem, max_evaluations, params);
                };
        }

        if (algorithm == "gwo")
        {
            using gwo = grey_wolf_optimizer<Dim>;
            typename gwo::parameters params
            {
                .n_solutions = n_solutions
            };

            return [max_evaluations, params](const optimization_problem<Dim>& problem) {
                return std::make_unique<gwo>(problem, max_evaluations, params);
                };
        }

        if (algorithm == "pso")
        {
            using pso = particle_swarm_optimization<Dim>;
            typename pso::parameters params
            {
                .n_solutions = n_solutions,
                .inertia = cfg.get("pso.inertia", 0.7f),
                .c1 = cfg.get("pso.c1", 1.5f),
                .c2 = cfg.get("pso.c2", 1.5f)
            };

            return [max_evaluations, params](const optimization_problem<Dim>& problem) {
                return std::make_unique<pso>(problem, max_evaluations, params);
                };
        }

        if (algorithm == "rcga")
        {
            using rcga = real_coded_genetic_algorithm<Dim>;
            typename rcga::parameters params
            {
                .n_solutions = n_solutions,
                .crossover_rate = cfg.get("rcga.crossover_rate", 0.8f),
                .mutation_rate = cfg.get("rcga.mutation_rate", 0.3f)
            };

            return [max_evaluations, params](const optimization_problem<Dim>& problem) {
                return std::make_unique<rcga>(problem, max_evaluations, params);
                };
        }

        if (algorithm == "sca")
        {
            using sca = sine_cosine_algorithm<Dim>;
            typename sca::parameters params
            {
                .n_solutions = n_solutions,
                .a = cfg.get("sca.a", 2.0f),
                .r3_max = cfg.get("sca.r3_max", 2.0f)
            };

            return [max_evaluations, params](const optimization_problem<Dim>& problem) {
                return std::make_unique<sca>(problem, max_evaluations, params);
                };
        }

        throw std::invalid_argument(std::string("Unknown algorithm: ") + std::string(algorithm));
    }
};