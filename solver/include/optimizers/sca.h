#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <string>
#include <vector>

#include "optimization_types.h"
#include "optimizer.h"
#include "problems/optimization_problem.h"
#include "random.h"


template <std::size_t Dim>
class sine_cosine_algorithm : public optimizer<Dim>
{
public:
	struct parameters
	{
		std::size_t n_solutions{};
		float a{};
		float r3_max{};
	};

	sine_cosine_algorithm(
		const optimization_problem<Dim>& problem,
		std::size_t max_evaluations,
		const parameters& parameters) :
		optimizer<Dim>(problem, max_evaluations),
		parameters_(parameters)
	{}

	metadata_list metadata() const noexcept override
	{
		return {
			{ "algorithm", "sca" },
			{ "n_solutions", std::to_string(parameters_.n_solutions) },
			{ "sca_a", std::to_string(parameters_.a) },
			{ "sca_r3_max", std::to_string(parameters_.r3_max) }
		};
	}


protected:
	void run() override
	{
		constexpr float two_pi = 2.0f * std::numbers::pi_v<float>;

		const optimization_bounds<Dim>& bounds = this->bounds();
		const auto& [n_solutions, a, r3_max] = parameters_;

		std::vector<solution> solutions(n_solutions);

		for (std::size_t s{}; s < n_solutions; ++s)
		{
			for (std::size_t d{}; d < Dim; ++d)
				solutions[s].parameters[d] = rng::uniform(bounds.lower[d], bounds.upper[d]);

			solutions[s].fitness = this->evaluate(solutions[s].parameters);
		}

		std::size_t iteration{};

		while (this->has_budget())
		{
			const float r1 = a * (1.0f - this->progress());

			for (std::size_t s{}; s < n_solutions; ++s)
			{
				const auto& best_params = this->best_parameters();

				for (std::size_t d{}; d < Dim; ++d)
				{
					const float r2 = rng::uniform(0.0f, two_pi);
					const float r3 = rng::uniform(0.0f, r3_max);

					const float distance = std::abs(r3 * best_params[d] - solutions[s].parameters[d]);
					const float trig_factor = rng::bernoulli(0.5f) ? std::sin(r2) : std::cos(r2);

					solutions[s].parameters[d] = std::clamp(
						solutions[s].parameters[d] + r1 * trig_factor * distance,
						bounds.lower[d],
						bounds.upper[d]
					);
				}

				solutions[s].fitness = this->evaluate(solutions[s].parameters);
			}

			this->report_iteration(++iteration);
		}
	}


private:
	const parameters parameters_;

	struct solution
	{
		std::array<float, Dim> parameters{};
		float fitness{};
	};
};