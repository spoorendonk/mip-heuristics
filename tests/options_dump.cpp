// Writes every HiGHS option, the patch's included, in HiGHS's options-file
// format to the path given.  bench/options_doc.py renders the patch's
// options from it into docs/options.md, and the `options_doc` test checks
// that page against it.
#include "Highs.h"

#include <cstdio>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fputs("usage: options_dump <file.txt>\n", stderr);
        return 2;
    }
    Highs highs;
    highs.setOptionValue("output_flag", false);
    return highs.writeOptions(argv[1]) == HighsStatus::kOk ? 0 : 1;
}
