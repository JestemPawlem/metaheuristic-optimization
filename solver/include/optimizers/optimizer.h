#pragma once

#include <cstddef>
#include <functional>
#include <string>

#include "optimization_types.h"


template <std::size_t Dim>
class optimizer
{
public:
    using iteration_callback = std::function<void(const iteration_data<Dim>&)>;

    virtual ~optimizer() = default;

    virtual metadata_list metadata() const noexcept { return {}; }

    virtual optimization_result<Dim> optimize(iteration_callback on_iteration = {}) = 0;
};