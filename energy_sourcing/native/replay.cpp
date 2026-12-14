// Run the workload over consecutive PV traces with a continuous clock.
#include "dual.cpp"
#include <array>

// Each row contains cumulative values after one more complete four-epoch task.
// The returned count excludes any partial task at the calendar boundary.
extern "C" int calendar_run(int tasks, int policy, double start, double end, double alpha,
                            double reference, double budget, const unsigned char* donors,
                            double* rows) {
    invalid_window = false;
    const int epochs = tasks * 4;
    const double target = (end - start) / epochs, b = budget / epochs;
    const double eta = 1. / std::sqrt(epochs), weights[] = {100., 10., 1.};
    double clock = start, queue = 0, mu[3] = {}, J = initial_J;
    int phase = 1;
    std::array<double, 7> total{}; // cost, demand kWh, green kWh, green bill, seconds, epsilon, grid-only cost
    for (int r = 0; r < epochs; ++r) {
        const int e = r % 4;
        if (e == 0) { J = initial_J; phase = 1; }
        double obs[3]; latest_observation(clock, alpha, obs);
        const auto& pred = epoch_means(J, phase);
        int a = 2; double fraction = 0;
        if (policy == 2) {
            double prices[] = {mu[0], mu[1]*time_target/target, mu[2]*time_target/target};
            Order order = decide(pred, clock, obs[0], std::max(0., budget-total[3]),
                                 b, reference/epochs, prices);
            a = order.action; fraction = order.fraction;
        } else if (policy == 3) {
            double shortfalls[5], scores[5];
            a = choose_action(pred.m[0], .1, weights[phase-1], queue, sigma, obs[0], shortfalls, scores);
        }
        const double* m = pred.m[a]; const int k = donors[r];
        const double t = m[0]*tr[a][e][k], d = m[1]*dr[a][e][k], q = m[2]/(m[0]*J);
        if (clock+t > end) return r/4;
        const double next = J*std::clamp(q+vr[a][e][k]+retention_shift(q,a,e),1e-12,1.);
        double g, cost, paid, base;
        if (policy == 2) {
            Bill bill = settle(clock,t,d,alpha,fraction,std::max(0.,budget-total[3]));
            g = bill.green; paid = bill.paid; base = bill.grid_only; cost = base+premium*g;
            mu[0] = std::max(0.,mu[0]+eta*(paid/b-1.));
            mu[1] = std::max(0.,mu[1]+eta*(t/target-1.));
            mu[2] = std::max(0.,mu[2]+eta*t*(next-sigma)/(sigma*target));
        } else {
            double bill[5]; account(policy,clock,t,d,alpha,1.,bill);
            g = bill[1]/joules_per_kwh; cost = bill[0]; base = bill[3];
            paid = policy == 1 ? g*ppa_delivered : 0.;
        }
        total[0]+=cost; total[1]+=d/joules_per_kwh; total[2]+=g; total[3]+=paid;
        total[4]+=t; total[5]+=t*next; total[6]+=base;
        if (e==3) std::copy(total.begin(),total.end(),rows+(r/4)*total.size());
        queue=std::max(0.,queue+t*(next-sigma)); phase=next_phase(phase,J,next); J=next; clock+=t;
    }
    return tasks;
}
