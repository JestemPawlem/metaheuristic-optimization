#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <string>
#include <vector>

#include "optimization_types.h"
#include "optimizers/optimizer.h"
#include "problems/optimization_problem.h"
#include "random.h"


template <std::size_t Dim>
class cuckoo_search : public optimizer<Dim>
{
public:
    struct parameters
    {
        std::size_t n_solutions{};
        float pa{};
    };

    cuckoo_search(
        const optimization_problem<Dim>& problem,
        std::size_t max_evaluations,
        const parameters& parameters) :
        optimizer<Dim>(problem, max_evaluations),
        parameters_(parameters)
    {}

    metadata_list metadata() const noexcept override
    {
        return {
            { "algorithm", "cs" },
            { "n_solutions", std::to_string(parameters_.n_solutions) },
            { "cs_pa", std::to_string(parameters_.pa) }
        };
    }


protected:
    void run() override
    {
        const optimization_bounds<Dim>& bounds = this->bounds();
        const auto& [n_solutions, pa] = parameters_;

        constexpr float beta = 1.5f;
        const float sigma_u = std::pow(
            (std::tgamma(1.0f + beta) * std::sin(std::numbers::pi_v<float> *beta / 2.0f)) /
            (std::tgamma((1.0f + beta) / 2.0f) * beta * std::pow(2.0f, (beta - 1.0f) / 2.0f)),
            1.0f / beta
        );

        auto draw_levy = [&]() -> float
            {
                float u = rng::normal(0.0f, sigma_u);
                float abs_v = std::max(std::abs(rng::normal()), std::numeric_limits<float>::min());
                return u / std::pow(abs_v, 1.0f / beta);
            };

        std::vector<solution> solutions(n_solutions);

        for (std::size_t i{}; i < n_solutions; ++i)
        {
            for (std::size_t d{}; d < Dim; ++d)
                solutions[i].parameters[d] = rng::uniform(bounds.lower[d], bounds.upper[d]);

            solutions[i].fitness = this->evaluate(solutions[i].parameters);
        }

        const std::size_t n_abandoned = std::min<std::size_t>(
            static_cast<std::size_t>(std::round(pa * static_cast<float>(n_solutions))),
            n_solutions - 1
        );
        const std::size_t n_keep = n_solutions - n_abandoned;

        std::size_t iteration{};

        while (this->has_budget())
        {
            for (std::size_t i{}; i < n_solutions; ++i)
            {
                const auto& best_params = this->best_parameters();
                std::array<float, Dim> new_parameters{};

                if (solutions[i].parameters == best_params)
                    continue;

                for (std::size_t d{}; d < Dim; ++d)
                {
                    float step_size = 0.35f * std::abs(draw_levy()) * (best_params[d] - solutions[i].parameters[d]);
                    new_parameters[d] = std::clamp(
                        solutions[i].parameters[d] + step_size,
                        bounds.lower[d],
                        bounds.upper[d]
                    );
                }

                if (new_parameters == solutions[i].parameters)
                    continue;

                float fitness = this->evaluate(new_parameters);

                if (fitness < solutions[i].fitness)
                {
                    solutions[i].parameters = new_parameters;
                    solutions[i].fitness = fitness;
                }
            }

            std::sort(solutions.begin(), solutions.end(), [](const solution& a, const solution& b) {
                return a.fitness < b.fitness;
                });

            for (std::size_t i = n_keep; i < n_solutions; ++i)
            {
                std::size_t base = rng::index(n_keep);
                std::size_t j = rng::index(n_keep);
                std::size_t k = rng::index(n_keep);
                while (k == j) k = rng::index(n_keep);

                std::array<float, Dim> new_parameters{};

                for (std::size_t d{}; d < Dim; ++d)
                {
                    new_parameters[d] = std::clamp(
                        solutions[base].parameters[d] + rng::uniform() * (solutions[j].parameters[d] - solutions[k].parameters[d]),
                        bounds.lower[d],
                        bounds.upper[d]
                    );
                }

                float fitness = this->evaluate(new_parameters);

                if (fitness < solutions[i].fitness)
                {
                    solutions[i].parameters = new_parameters;
                    solutions[i].fitness = fitness;
                }
            }

            this->report_iteration(++iteration);
        }
    }


private:
    const parameters parameters_;

    struct solution
    {
        std::array<float, Dim> parameters{};
        float fitness = std::numeric_limits<float>::max();
    };
};