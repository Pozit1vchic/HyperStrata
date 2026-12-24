#pragma once
#include "policy.hpp"
namespace hyperstrata_internal::hks {
// Internal C++ API used only by the standalone qualifier linked to the exact production kernel library.
bool current_identity(Identity& out);
void qualification_mode(int mode, Key key);  // current host thread only; -1=production, 0=old, 1=trial
unsigned long long qualification_visits();   // confirms the public dispatcher reached the measured branch
}
