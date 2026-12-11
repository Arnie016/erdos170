// Exact parametric integer-set proof. Requires libisl (https://libisl.sourceforge.io/).
#include <isl/cpp.h>
#include <isl/ctx.h>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using std::string;

// A point has doubled coordinate p*(4*r+3)+s. The index t is local to a block.
struct Block {
    string bounds, p, s;
};

std::vector<Block> surviving_blocks(const string& t) {
    return {
        {"0 <= "+t+" < r", "0", "2*"+t},                       // left cap, without r
        {"1 <= "+t+" <= r", t, "-"+t},                         // left progression
        {"1 <= "+t+" <= 2*r", "r+1+2*"+t, "-r-1"},             // middle, without L
        {"1 <= "+t+" <= r", "5*r+1+"+t, t+"-r-1"},             // right progression
        {"0 <= "+t+" <= r", "6*r+2", "2*"+t},                  // right cap
        {t+" = 0", "2", "2*r"}                                // insertion at 5*r+3
    };
}

void prove(isl::ctx ctx) {
    const string space = "{ [r,p,s] : ";
    const isl::set domain(ctx,space+
        "r >= 5 and 0 <= s < 4*r+3 and p >= 0 and p+s > 0 and "
        "(p < 6*r+2 or (p = 6*r+2 and s <= 2*r)) and "
        "exists (h : p+s = 2*h) }");
    auto covered = isl::set::empty(domain.space());
    for (const auto& x : surviving_blocks("i")) {
        for (const auto& y : surviving_blocks("j")) {
            const string dp = "("+y.p+")-("+x.p+")";
            const string ds = "("+y.s+")-("+x.s+")";
            // Each raw s is in [-r-1,2r]. A negative remainder needs one borrow.
            const string relation = "((p = "+dp+" and s = "+ds+") or "
                "(p = "+dp+"-1 and s = "+ds+"+4*r+3))";
            const isl::set pair(ctx,space+"exists (i,j : "+x.bounds+" and "+
                y.bounds+" and "+relation+") }");
            covered = covered.unite(domain.intersect(pair));
        }
    }
    const auto missing = domain.subtract(covered.coalesce()).coalesce();
    const isl::set expected(ctx,space+"r >= 5 and ("
        "(p = r and s = 3*r+2) or "
        "(exists (k : 0 <= k <= r+1 and p = 4*r+k and s = k)) or "
        "(p = 5*r and s = r+2) or (p = 5*r+1 and s = r+3) or "
        "(p = 6*r+1 and s = 2*r+3)) }");
    if (!expected.subtract(missing).is_empty())
        throw std::runtime_error("A predicted hole is represented or outside the domain");
    if (!missing.subtract(expected).is_empty())
        throw std::runtime_error("An unlisted distance is missing");

    const isl::set first(ctx, space+"r >= 5 and p = r and s = 3*r+2 }");
    const isl::set unit(ctx, space+"r >= 5 and p = 0 and s = 2 }");
    if (missing.is_equal(expected.subtract(first)) || missing.is_equal(expected.unite(unit)))
        throw std::runtime_error("Omitted-hole or covered-unit control failed");
    std::cout << "PASS both integer-set differences are empty for all r >= 5\n"
              << "PASS removing the L hole or inserting unit distance changes the answer\n";
}

int main() {
    isl_ctx* context = isl_ctx_alloc();
    try {
        prove(isl::ctx(context));
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        isl_ctx_free(context);
        return 1;
    }
    isl_ctx_free(context);
}
