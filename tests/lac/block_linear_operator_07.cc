// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------

// Copies of a block operator keep their action after reassigning the original.

#include <deal.II/lac/block_linear_operator.h>
#include <deal.II/lac/block_vector.h>

#include "../tests.h"


int
main()
{
  initlog();

  const auto identity = identity_operator<Vector<double>>(
    [](Vector<double> &v, const bool omit_zeroing_entries) {
      v.reinit(1, omit_zeroing_entries);
    });
  const auto zero     = null_operator(identity);
  auto       original = block_operator<2, 2, BlockVector<double>>(
    {{{{identity, 2. * identity}}, {{3. * identity, zero}}}});

  const auto copy = original;
  original        = block_diagonal_operator<2, BlockVector<double>>(identity);

  BlockVector<double> src, dst;
  copy.reinit_domain_vector(src, false);
  copy.reinit_range_vector(dst, false);
  src.block(0)[0] = 2.;
  src.block(1)[0] = 1.;

  copy.vmult(dst, src);
  deallog << "vmult: " << dst.block(0)[0] << ' ' << dst.block(1)[0]
          << std::endl;
  copy.vmult_add(dst, src);
  deallog << "vmult_add: " << dst.block(0)[0] << ' ' << dst.block(1)[0]
          << std::endl;
  copy.Tvmult(dst, src);
  deallog << "Tvmult: " << dst.block(0)[0] << ' ' << dst.block(1)[0]
          << std::endl;
  copy.Tvmult_add(dst, src);
  deallog << "Tvmult_add: " << dst.block(0)[0] << ' ' << dst.block(1)[0]
          << std::endl;
}
