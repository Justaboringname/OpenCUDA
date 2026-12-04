// cartpole.metal:CartPole(小车倒立摆)环境走一步。一个线程管一个环境,N 个环境同时走。
//
// 小车上用铰链立着一根杆,每一步只能把小车往左或往右推一下(力 ±10 N),目标是杆不倒、车不出界。
// 状态 4 个数:小车位置 x、速度 ẋ,杆偏离竖直方向的角度 θ(弧度)、角速度 θ̇。
// 问题出自 Barto、Sutton、Anderson (1983),"Neuronlike adaptive elements that can solve difficult learning
// control problems",IEEE Trans. SMC 13(5);Gymnasium 的文档说它的 CartPole 对应这篇论文描述的版本。式子、常数、积分
// 顺序、结束条件和奖励照 Gymnasium 的 CartPole-v1(cartpole.py 的 step(),默认的欧拉积分)写,2026-12-03 对着
// GitHub 上 Farama-Foundation/Gymnasium 的源码逐项核对过;本机没装 Gymnasium,没和它的输出对拍:
//     temp = (F + m·l·θ̇²·sinθ) / M          m 杆重 0.1,M 车加杆 1.1,l 是杆长的一半 0.5,g = 9.8
//     θ̈ = (g·sinθ - cosθ·temp) / (l·(4/3 - m·cos²θ / M))
//     ẍ = temp - m·l·θ̈·cosθ / M
//     x ← x + τ·ẋ,ẋ ← ẋ + τ·ẍ,θ ← θ + τ·θ̇,θ̇ ← θ̇ + τ·θ̈      τ = 0.02 秒,位置用的是旧速度
// 走完以后 |x| > 2.4 或 |θ| > 12° 就结束。每走一步奖励 1,让它结束的那一步也算,所以一局的总奖励
// 就是这局走了几步。Gymnasium 用 float64 算,这里是 float32,轨迹会慢慢分开;统计上差多少没量过。
//
// 和 Gymnasium 的另一处不同:不自动重置。已经结束的环境不再动,奖励记 0,所以整批环境可以一起从头
// 走满 steps 步(CartPole-v1 每局最多 500 步),每局都是完整的一局。
// 数据按环境排:obs、actions、rewards 都是 [n, steps] 的表,第 i 个环境第 t 步在 k = i·steps + t
// (obs 每格 4 个数)。先把走之前的状态记进 obs,策略就是看着它选的动作,再走一步。state、done
// 原地改;每个线程只碰自己那个环境的格子,没有数据竞争。done 是 0 或 1 的 float,方便直接求和。
//
// 等价的 CUDA 写法:
//
//   #define GRAVITY 9.8f
//   #define MASS_POLE 0.1f
//   #define TOTAL_MASS 1.1f
//   #define HALF_LENGTH 0.5f
//   #define POLEMASS_LENGTH 0.05f
//   #define FORCE_MAG 10.0f
//   #define TAU 0.02f
//   #define X_LIMIT 2.4f
//   #define THETA_LIMIT 0.20943951f
//   __global__ void cartpole_step(unsigned int n, unsigned int steps, unsigned int t,
//                                 const unsigned int* actions, float* state, float* done,
//                                 float* obs, float* rewards)
//   {
//       unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
//       if (i >= n || t >= steps) return;
//       unsigned int k = i * steps + t;
//       float x = state[4 * i], x_dot = state[4 * i + 1];
//       float theta = state[4 * i + 2], theta_dot = state[4 * i + 3];
//       obs[4 * k] = x;
//       obs[4 * k + 1] = x_dot;
//       obs[4 * k + 2] = theta;
//       obs[4 * k + 3] = theta_dot;
//       if (done[i] > 0.0f) {
//           rewards[k] = 0.0f;
//           return;
//       }
//       float force = actions[k] == 1 ? FORCE_MAG : -FORCE_MAG;
//       float costheta = cosf(theta), sintheta = sinf(theta);
//       float temp = (force + POLEMASS_LENGTH * (theta_dot * theta_dot) * sintheta) / TOTAL_MASS;
//       float thetaacc = (GRAVITY * sintheta - costheta * temp)
//                        / (HALF_LENGTH * (4.0f / 3.0f - MASS_POLE * (costheta * costheta) / TOTAL_MASS));
//       float xacc = temp - POLEMASS_LENGTH * thetaacc * costheta / TOTAL_MASS;
//       x = x + TAU * x_dot;
//       x_dot = x_dot + TAU * xacc;
//       theta = theta + TAU * theta_dot;
//       theta_dot = theta_dot + TAU * thetaacc;
//       state[4 * i] = x;
//       state[4 * i + 1] = x_dot;
//       state[4 * i + 2] = theta;
//       state[4 * i + 3] = theta_dot;
//       rewards[k] = 1.0f;
//       done[i] = (x < -X_LIMIT || x > X_LIMIT || theta < -THETA_LIMIT || theta > THETA_LIMIT) ? 1.0f : 0.0f;
//   }
//
//   cartpole_step<<<(n + 255) / 256, 256>>>(n, steps, t, d_actions, d_state, d_done, d_obs, d_rewards);
//
// 动作只认 1(往右推),别的值一律往左推。Gymnasium 的 step() 先断言动作是 0 或 1,碰不到别的值。

#include <metal_stdlib>
using namespace metal;

constant constexpr float GRAVITY = 9.8f;
constant constexpr float MASS_POLE = 0.1f;
constant constexpr float TOTAL_MASS = 1.1f;          // 车 1.0 + 杆 0.1
constant constexpr float HALF_LENGTH = 0.5f;         // Gymnasium 叫 length,注释说它其实是杆长的一半
constant constexpr float POLEMASS_LENGTH = 0.05f;    // MASS_POLE · HALF_LENGTH
constant constexpr float FORCE_MAG = 10.0f;
constant constexpr float TAU = 0.02f;
constant constexpr float X_LIMIT = 2.4f;
constant constexpr float THETA_LIMIT = 0.20943951f;  // 12° = 12·2π/360 弧度

kernel void cartpole_step(constant uint&     n       [[buffer(0)]],
                          constant uint&     steps   [[buffer(1)]],
                          constant uint&     t       [[buffer(2)]],
                          device const uint* actions [[buffer(3)]],
                          device float*      state   [[buffer(4)]],
                          device float*      done    [[buffer(5)]],
                          device float*      obs     [[buffer(6)]],
                          device float*      rewards [[buffer(7)]],
                          uint i [[thread_position_in_grid]])
{
    if (i >= n || t >= steps) return;
    uint k = i * steps + t;
    float x = state[4 * i], x_dot = state[4 * i + 1];
    float theta = state[4 * i + 2], theta_dot = state[4 * i + 3];
    obs[4 * k] = x;
    obs[4 * k + 1] = x_dot;
    obs[4 * k + 2] = theta;
    obs[4 * k + 3] = theta_dot;
    if (done[i] > 0.0f) {
        rewards[k] = 0.0f;
        return;
    }
    float force = actions[k] == 1 ? FORCE_MAG : -FORCE_MAG;
    float costheta = cos(theta), sintheta = sin(theta);
    float temp = (force + POLEMASS_LENGTH * (theta_dot * theta_dot) * sintheta) / TOTAL_MASS;
    float thetaacc = (GRAVITY * sintheta - costheta * temp)
                     / (HALF_LENGTH * (4.0f / 3.0f - MASS_POLE * (costheta * costheta) / TOTAL_MASS));
    float xacc = temp - POLEMASS_LENGTH * thetaacc * costheta / TOTAL_MASS;
    x = x + TAU * x_dot;
    x_dot = x_dot + TAU * xacc;
    theta = theta + TAU * theta_dot;
    theta_dot = theta_dot + TAU * thetaacc;
    state[4 * i] = x;
    state[4 * i + 1] = x_dot;
    state[4 * i + 2] = theta;
    state[4 * i + 3] = theta_dot;
    rewards[k] = 1.0f;
    done[i] = (x < -X_LIMIT || x > X_LIMIT || theta < -THETA_LIMIT || theta > THETA_LIMIT) ? 1.0f : 0.0f;
}
