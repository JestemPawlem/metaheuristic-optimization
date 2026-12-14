#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <limits>
#include <string>

#include "optimization_types.h"
#include "problems/optimization_problem.h"

template <std::size_t Dim>
class optimizer
{
public:
    using iteration_callback = std::function<void(const iteration_data<Dim>&)>;

    explicit optimizer(const optimization_problem<Dim>& problem, std::size_t max_evaluations) noexcept
        : problem_(problem), max_evaluations_(max_evaluations)
    {}

    virtual ~optimizer() = default;

    virtual metadata_list metadata() const noexcept { return {}; }

    std::size_t evaluations() const noexcept { return eval_count_; }
    std::size_t max_evaluations() const noexcept { return max_evaluations_; }

    optimization_result<Dim> optimize(iteration_callback on_iteration = {})
    {
        eval_count_ = 0;
        best_fitness_ = std::numeric_limits<float>::infinity();
        best_parameters_ = {};
        on_iteration_ = std::move(on_iteration);

        run();

        return optimization_result<Dim>{
            eval_count_,
                best_parameters_,
                best_fitness_
        };
    }

protected:
    float evaluate(const std::array<float, Dim>& params)
    {
        if (eval_count_ >= max_evaluations_)
            return std::numeric_limits<float>::infinity();

        ++eval_count_;
        const float fitness = problem_.evaluate(params);

        if (fitness < best_fitness_)
        {
            best_fitness_ = fitness;
            best_parameters_ = params;
        }

        return fitness;
    }

    bool has_budget() const noexcept
    {
        return eval_count_ < max_evaluations_;
    }

    float progress() const noexcept
    {
        return static_cast<float>(eval_count_) / static_cast<float>(max_evaluations_);
    }

    void report_iteration(std::size_t iteration) const
    {
        if (on_iteration_)
        {
            on_iteration_(iteration_data<Dim>{
                iteration,
                    best_parameters_,
                    best_fitness_
            });
        }
    }

    const optimization_bounds<Dim>& bounds() const noexcept { return problem_.bounds(); }
    const std::array<float, Dim>& best_parameters() const noexcept { return best_parameters_; }
    float best_fitness() const noexcept { return best_fitness_; }

    virtual void run() = 0;

private:
    const optimization_problem<Dim>& problem_;
    std::size_t eval_count_{};
    std::size_t max_evaluations_{};
    std::array<float, Dim> best_parameters_{};
    float best_fitness_{ std::numeric_limits<float>::infinity() };
    iteration_callback on_iteration_{};
};