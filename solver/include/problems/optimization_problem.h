#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "optimization_types.h"


template <std::size_t Dim>
class optimization_problem
{
public:
    using metadata_list = std::vector<std::pair<std::string, std::string>>;

    virtual ~optimization_problem() = default;

    virtual const optimization_bounds<Dim>& bounds() const noexcept = 0;

    virtual const std::array<std::string, Dim>& parameter_names() const noexcept = 0;

    virtual float evaluate(const std::array<float, Dim>& parameters) const = 0;

    virtual std::span<const std::string> metric_names() const noexcept
    {
        return {};
    }

    virtual std::vector<float> compute_metrics(const std::array<float, Dim>&) const
    {
        return {};
    }

    virtual metadata_list metadata() const
    {
        return {};
    }
};