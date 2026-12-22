// PopFlick: a Gazebo (gz-sim 8, Harmonic) world system that performs one kickflip attempt on command.
//
//   ready   the board is held still at the tail-strike attitude (tail tip on the ground, nose up pitch0),
//           as if the back foot were pressing the tail down, for `hold` seconds.
//   pop     t = 0: in one physics step every link of the board gets the rigid-body velocity
//           "centre of mass rising at v0, pitching nose-up at w0" (the result of the pop).
//   flick   t = delay: the front foot (a point on a springy leg) touches the grip at (xs, ys) and moves in a
//           straight line, relative to the falling board: horizontal speed vh at angle theta to the centreline
//           (+ = toward the right edge), vertical speed vz. It presses on the real deck surface (concave,
//           kicks, outline: src/deck_surface.hpp) with a 5 kN/m leg spring and grip friction mu, until it
//           slides off the edge or lifts away.
//   free    the board spins on its own (the in-board weights may act, via ros2_control).
//   catch   t = T: the result is scored; if the board is within catch_max_err of flat, the feet "catch" it:
//           a damped torque levels it and stops the spin (an IMU signature like a real catch).
//
// The contact law, the start state and the scoring are the same as tools/pop_flick.py, so the inputs found by
// tools/search_flick.py in MuJoCo can be replayed here.
//
// Interface (gz-transport; bridged to ROS 2 by config/bridge_pop.yaml):
//   /pop_flick/attempt   gz.msgs.StringMsg  in   "key=value ..." e.g. "id=7 v0=5 w0=5 delay=0.05 T=0.3 vh=2.2 ..."
//   /pop_flick/events    gz.msgs.StringMsg  out  "event=<ready|launch|foot_on|foot_off|catch|done> t=... ..."
//   /pop_flick/truth     gz.msgs.Odometry   out  1 kHz: deck pose; twist = CoM velocity and deck angular
//                                                velocity, both in the WORLD frame
//   /pop_flick/foot      gz.msgs.Wrench     out  1 kHz: foot force on the deck (world frame); zero off contact
//   /pop_flick/foot_pose gz.msgs.Pose       out  1 kHz: foot point (world frame)

#include <atomic>
#include <cmath>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <gz/common/Console.hh>
#include <gz/math/Matrix3.hh>
#include <gz/math/Pose3.hh>
#include <gz/math/Quaternion.hh>
#include <gz/math/Vector3.hh>
#include <gz/msgs/odometry.pb.h>
#include <gz/msgs/pose.pb.h>
#include <gz/msgs/stringmsg.pb.h>
#include <gz/msgs/wrench.pb.h>
#include <gz/msgs/Utility.hh>
#include <gz/plugin/Register.hh>
#include <gz/sim/Link.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/sim/World.hh>
#include <gz/sim/components/Inertial.hh>
#include <gz/sim/components/Model.hh>
#include <gz/sim/components/Name.hh>
#include <gz/transport/Node.hh>

#include <ament_index_cpp/get_package_share_directory.hpp>

#include "deck_surface.hpp"

namespace skateboard_sim
{
using gz::math::Matrix3d;
using gz::math::Pose3d;
using gz::math::Quaterniond;
using gz::math::Vector3d;
using gz::sim::Entity;
using gz::sim::EntityComponentManager;

namespace
{
double secs(const std::chrono::steady_clock::duration &d)
{
  return std::chrono::duration<double>(d).count();
}

std::string fmt(double v)
{
  std::ostringstream s;
  s.precision(6);
  s << v;
  return s.str();
}

// Snapshot of one link: centre of mass, velocities, mass and inertia, all in the world frame.
struct LinkState
{
  gz::sim::Link link;
  Vector3d origin, com, v_com, w;
  Quaterniond rot;
  double m{0};
  Matrix3d I;  // about the link's own CoM, world axes
};
}  // namespace

class PopFlick : public gz::sim::System,
                 public gz::sim::ISystemConfigure,
                 public gz::sim::ISystemPreUpdate,
                 public gz::sim::ISystemPostUpdate
{
  enum class Phase { WaitModel, Idle, Ready, Air, Contact, Free, Caught, Done };

  struct Attempt
  {
    std::string id{"0"};
    double v0{5.0}, w0{5.0}, delay{0.05}, T{0.30}, hold{0.30}, settle{-1};  // settle < 0: the world's value
    double vh{0}, vz{0}, theta{30.0}, xs{0.13}, ys{0.01}, mu{1.0};
    bool flick{false}, catch_on{true};
    // start=free (tre flips): the attempt starts when the feet leave the board. The board is held at the
    // feet-off pose (height z, attitude roll/pitch/yaw in deg, pitch + = nose up), then given in one step
    // the centre-of-mass velocity (cvx, cvy, cvz) and the body angular velocity (wx, wy, wz). No foot.
    bool free{false};
    double wx{0}, wy{0}, wz{0}, cvx{0}, cvy{0}, cvz{1.6}, roll_s{0}, pitch_s{0}, yaw_s{0}, z_s{0.45};
  };

public:
  // ------------------------------------------------------------------------------------------- configure
  void Configure(const Entity &_entity, const std::shared_ptr<const sdf::Element> &_sdf,
                 EntityComponentManager &, gz::sim::EventManager &) override
  {
    world_ = _entity;
    auto get = [&](const char *k, double d) { return _sdf->Get<double>(k, d).first; };
    auto gets = [&](const char *k, const std::string &d) { return _sdf->Get<std::string>(k, d).first; };
    model_name_ = gets("model", "skateboard");
    link_name_ = gets("link", "deck");
    foot_model_name_ = gets("foot_model", "front_foot");
    k_leg_ = get("k_leg", 5000.0);
    c_leg_ = get("c_leg", 60.0);
    max_press_ = get("max_press", 0.15);
    v_eps_ = get("v_eps", 0.02);
    clearance_ = get("clearance", 0.001);
    catch_kp_ = get("catch_kp", 3600.0);
    catch_kd_ = get("catch_kd", 120.0);
    catch_max_err_ = get("catch_max_err", 45.0);
    catch_hold_ = get("catch_hold", 0.6);
    after_ = get("settle", 0.8);
    pub_period_ = 1.0 / get("publish_rate", 1000.0);
    const std::string ns = gets("namespace", "/pop_flick");

    std::string geo = gets("geometry_file", "");
    if (geo.empty())
      geo = ament_index_cpp::get_package_share_directory("skateboard_sim") + "/config/pop_geometry.txt";
    deck_.load(geo);

    node_.Subscribe(ns + "/attempt", &PopFlick::OnAttempt, this);
    pub_events_ = node_.Advertise<gz::msgs::StringMsg>(ns + "/events");
    pub_truth_ = node_.Advertise<gz::msgs::Odometry>(ns + "/truth");
    pub_foot_ = node_.Advertise<gz::msgs::Wrench>(ns + "/foot");
    pub_foot_pose_ = node_.Advertise<gz::msgs::Pose>(ns + "/foot_pose");
    gzmsg << "[PopFlick] geometry " << geo << ", tail-strike pitch " << deck_.pitch0 * 180 / M_PI
          << " deg; send attempts on " << ns << "/attempt\n";
  }

  // ------------------------------------------------------------------------------------------- pre-update
  void PreUpdate(const gz::sim::UpdateInfo &_info, EntityComponentManager &_ecm) override
  {
    if (_info.paused) return;
    dt_ = secs(_info.dt);
    sim_now_ = secs(_info.simTime) - dt_;  // time of the state seen now
    if (phase_ == Phase::WaitModel && !FindModel(_ecm)) return;

    {  // a new command?
      std::lock_guard<std::mutex> lock(cmd_mutex_);
      if (pending_) {
        a_ = *pending_;
        pending_.reset();
        StartAttempt(_info);
      }
    }
    // simulation time of the state we can see now (end of the previous step), relative to the launch
    const double now = secs(_info.simTime) - dt_;
    const double t = now - t_launch_;
    Snapshot(_ecm);

    switch (phase_) {
      case Phase::Ready: {
        if (hold_steps_ < 6 || now - t_ready_ < a_.hold) {
          HoldAtStart(_ecm, Vector3d::Zero, Vector3d::Zero);
          if (hold_steps_ == 6) {  // teleport finished: the recorded part of the attempt starts here
            t_ready_ = now;
            if (send_ready_) Event("ready", 0, ready_kv_);
          }
        } else {
          // the pop: rigid-body velocity, CoM rising at v0, pitching nose-up at w0 (deck y axis)
          if (a_.free) {   // feet off: the trick's own spin and the centre-of-mass velocity
            const Vector3d w = links_[deck_i_].rot.RotateVector(Vector3d(a_.wx, a_.wy, a_.wz));
            HoldAtStart(_ecm, Vector3d(a_.cvx, a_.cvy, a_.cvz), w);
          } else {         // the pop: CoM rising at v0, pitching nose-up at w0
            const Vector3d w = links_[deck_i_].rot.RotateVector(Vector3d(0, -a_.w0, 0));
            HoldAtStart(_ecm, Vector3d(0, 0, a_.v0), w);
          }
          t_launch_ = secs(_info.simTime);  // the state after this step is t = 0
          phase_ = Phase::Air;
          launched_ = false;
        }
        break;
      }
      case Phase::Air:
        if (!launched_) {  // first look at the state right after the pop: start values for the score
          launched_ = true;
          com0_ = com_;
          roll_ = 0;
          yaw_ = 0;
          heading_prev_ = std::nan("");
          const Vector3d wb = links_[deck_i_].rot.RotateVectorReverse(links_[deck_i_].w);
          Event("launch", t, {{"v0_meas", vcom_.Z()}, {"w0_meas", -wb.Y()},
                              {"pitch0_deg", deck_.pitch0 * 180 / M_PI}});
        }
        if (a_.flick && t >= std::max(0.0, a_.delay) - 1e-12) StartFoot(t);
        if (phase_ == Phase::Contact) FootStep(_ecm, t);
        break;
      case Phase::Contact:
        FootStep(_ecm, t);
        break;
      case Phase::Caught: {
        if (t > a_.T + catch_hold_) { phase_ = Phase::Free; break; }
        // the feet: a damped torque that levels the deck (keeping its heading) and stops the spin
        const auto &dk = links_[deck_i_];
        const Vector3d xb = dk.rot.RotateVector(Vector3d::UnitX);
        const Quaterniond target(0, 0, std::atan2(xb.Y(), xb.X()));
        Quaterniond qe = dk.rot * target.Inverse();
        if (qe.W() < 0) qe = Quaterniond(-qe.W(), -qe.X(), -qe.Y(), -qe.Z());
        Vector3d axis;
        double ang;
        qe.AxisAngle(axis, ang);
        const Vector3d acc = -catch_kp_ * (axis * ang) - catch_kd_ * dk.w;
        dk.link.AddWorldWrench(_ecm, Vector3d::Zero, Isys_ * acc);
        break;
      }
      default:
        break;
    }
    // the visible foot
    if (foot_model_ != gz::sim::kNullEntity) {
      const bool show = foot_.active || (foot_.started && t - foot_.t_end < 0.06);
      const Vector3d p = show ? foot_.P : Vector3d(0, 0, -2.0);
      gz::sim::Model(foot_model_).SetWorldPoseCmd(_ecm, Pose3d(p, Quaterniond::Identity));
      HoldStill(_ecm, foot_link_);
    }
  }

  // ------------------------------------------------------------------------------------------- post-update
  void PostUpdate(const gz::sim::UpdateInfo &_info, const EntityComponentManager &_ecm) override
  {
    if (_info.paused || phase_ == Phase::WaitModel || links_.empty()) return;
    const double now = secs(_info.simTime);
    sim_now_ = now;
    const double t = now - t_launch_;
    SnapshotConst(_ecm);
    const auto &dk = links_[deck_i_];

    if (phase_ == Phase::Air || phase_ == Phase::Contact || phase_ == Phase::Free) {
      if (launched_ && t <= a_.T + 1e-9) {
        roll_ += dk.rot.RotateVectorReverse(dk.w).X() * dt_;   // flip: body roll
        // shove-it: how far the nose turned about the vertical (heading of the nose, unwrapped)
        const Vector3d xb = dk.rot.RotateVector(Vector3d::UnitX);
        const double h = std::atan2(xb.Y(), xb.X());
        if (!std::isnan(heading_prev_)) yaw_ += std::remainder(h - heading_prev_, 2 * M_PI);
        heading_prev_ = h;
      }
      if (launched_ && t >= a_.T - 1e-9 && !scored_) Score(t);
    }
    if ((phase_ == Phase::Free || phase_ == Phase::Caught) && scored_ && t >= a_.T + catch_hold_ + (a_.settle >= 0 ? a_.settle : after_)) {
      phase_ = Phase::Done;
      Event("done", t, {});
    }
    // ground truth at publish_rate
    if (now + 1e-9 >= next_pub_) {
      next_pub_ = now + pub_period_ - 1e-9;
      const auto stamp = gz::msgs::Convert(_info.simTime);
      gz::msgs::Odometry od;
      *od.mutable_header()->mutable_stamp() = stamp;
      auto *fr = od.mutable_header()->add_data();
      fr->set_key("frame_id");
      fr->add_value("world");
      auto *ch = od.mutable_header()->add_data();
      ch->set_key("child_frame_id");
      ch->add_value(link_name_);
      gz::msgs::Set(od.mutable_pose(), Pose3d(dk.origin, dk.rot));
      gz::msgs::Set(od.mutable_twist()->mutable_linear(), vcom_);
      gz::msgs::Set(od.mutable_twist()->mutable_angular(), dk.w);
      pub_truth_.Publish(od);
      gz::msgs::Wrench wr;
      *wr.mutable_header()->mutable_stamp() = stamp;
      gz::msgs::Set(wr.mutable_force(), foot_.active ? foot_.F : Vector3d::Zero);
      gz::msgs::Set(wr.mutable_torque(), Vector3d::Zero);
      pub_foot_.Publish(wr);
      gz::msgs::Pose fp;
      *fp.mutable_header()->mutable_stamp() = stamp;
      gz::msgs::Set(&fp, Pose3d(foot_.P, Quaterniond::Identity));
      *fp.mutable_header()->mutable_stamp() = stamp;
      pub_foot_pose_.Publish(fp);
    }
  }

private:
  // ------------------------------------------------------------------------------------------- commands
  void OnAttempt(const gz::msgs::StringMsg &_msg)
  {
    Attempt a;
    std::istringstream ss(_msg.data());
    std::string tok;
    std::string unknown;
    while (ss >> tok) {
      const auto eq = tok.find('=');
      if (eq == std::string::npos) continue;
      const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
      try {
        if (k == "id") a.id = v;
        else if (k == "v0") a.v0 = std::stod(v);
        else if (k == "w0") a.w0 = std::stod(v);
        else if (k == "delay") a.delay = std::stod(v);
        else if (k == "T" || k == "catch_time") a.T = std::stod(v);
        else if (k == "hold") a.hold = std::stod(v);
        else if (k == "settle") a.settle = std::stod(v);
        else if (k == "vh") { a.vh = std::stod(v); a.flick = true; }
        else if (k == "vz") { a.vz = std::stod(v); a.flick = true; }
        else if (k == "theta") a.theta = std::stod(v);
        else if (k == "xs") a.xs = std::stod(v);
        else if (k == "ys") a.ys = std::stod(v);
        else if (k == "mu") a.mu = std::stod(v);
        else if (k == "flick") a.flick = std::stod(v) != 0;
        else if (k == "catch") a.catch_on = std::stod(v) != 0;
        else if (k == "control") {}  // for flip_controller.py (weight correction on/off), not used here
        else if (k == "start") a.free = (v == "free");
        else if (k == "wx") a.wx = std::stod(v);
        else if (k == "wy") a.wy = std::stod(v);
        else if (k == "wz") a.wz = std::stod(v);
        else if (k == "cvx") a.cvx = std::stod(v);
        else if (k == "cvy") a.cvy = std::stod(v);
        else if (k == "cvz") a.cvz = std::stod(v);
        else if (k == "roll") a.roll_s = std::stod(v);
        else if (k == "pitch") a.pitch_s = std::stod(v);
        else if (k == "yaw") a.yaw_s = std::stod(v);
        else if (k == "z") a.z_s = std::stod(v);
        else unknown += k + ",";
      } catch (...) {
        unknown += k + ",";
      }
    }
    if (!unknown.empty()) gzwarn << "[PopFlick] ignored keys: " << unknown << "\n";
    std::lock_guard<std::mutex> lock(cmd_mutex_);
    pending_ = a;
  }

  void StartAttempt(const gz::sim::UpdateInfo &_info)
  {
    phase_ = Phase::Ready;
    hold_steps_ = 0;
    t_ready_ = secs(_info.simTime) - dt_;
    t_launch_ = 1e9;
    scored_ = false;
    launched_ = false;
    roll_ = 0;
    yaw_ = 0;
    heading_prev_ = std::nan("");
    impulse_ = Vector3d::Zero;
    peak_F_ = 0;
    t_contact_ = 0;
    foot_ = Foot{};
    ready_kv_ = {{"v0", a_.v0}, {"w0", a_.w0}, {"delay", a_.delay}, {"T", a_.T}, {"vh", a_.vh}, {"vz", a_.vz},
                 {"theta", a_.theta}, {"xs", a_.xs}, {"ys", a_.ys}, {"flick", a_.flick ? 1.0 : 0.0},
                 {"free", a_.free ? 1.0 : 0.0}, {"wx", a_.wx}, {"wy", a_.wy}, {"wz", a_.wz}};
    send_ready_ = true;  // sent once the board is in place (see Phase::Ready)
  }

  // ------------------------------------------------------------------------------------------- model
  bool FindModel(EntityComponentManager &_ecm)
  {
    const Entity m = _ecm.EntityByComponents(gz::sim::components::Model(),
                                             gz::sim::components::Name(model_name_));
    if (m == gz::sim::kNullEntity) return false;
    links_.clear();
    for (const Entity e : gz::sim::Model(m).Links(_ecm)) {
      LinkState s;
      s.link = gz::sim::Link(e);
      s.link.EnableVelocityChecks(_ecm, true);
      const auto *in = _ecm.Component<gz::sim::components::Inertial>(e);
      if (!in) continue;
      if (s.link.Name(_ecm).value_or("") == link_name_) deck_i_ = links_.size();
      links_.push_back(s);
    }
    if (links_.empty() || deck_i_ >= links_.size()) return false;
    model_ = m;
    const Entity f = _ecm.EntityByComponents(gz::sim::components::Model(),
                                             gz::sim::components::Name(foot_model_name_));
    if (f != gz::sim::kNullEntity) {
      foot_model_ = f;
      const auto fl = gz::sim::Model(f).Links(_ecm);
      if (!fl.empty()) {
        foot_link_.link = gz::sim::Link(fl.front());
        foot_link_.link.EnableVelocityChecks(_ecm, true);
      }
    }
    gravity_ = gz::sim::World(world_).Gravity(_ecm).value_or(Vector3d(0, 0, -9.81));
    // wait at the start pose until the first attempt arrives
    a_ = Attempt{};
    a_.hold = 1e18;
    phase_ = Phase::Ready;
    hold_steps_ = 0;
    send_ready_ = false;
    t_ready_ = 0;
    double mass = 0;
    for (auto &l : links_) mass += _ecm.Component<gz::sim::components::Inertial>(l.link.Entity())->Data().MassMatrix().Mass();
    gzmsg << "[PopFlick] found model '" << model_name_ << "': " << links_.size() << " links, "
          << mass << " kg, gravity " << gravity_ << "\n";
    return true;
  }

  // read every link's state (world frame) and the system totals
  void Fill(LinkState &s, const EntityComponentManager &_ecm) const
  {
    const Entity e = s.link.Entity();
    const Pose3d X = gz::sim::worldPose(e, _ecm);
    const auto &in = _ecm.Component<gz::sim::components::Inertial>(e)->Data();
    s.origin = X.Pos();
    s.rot = X.Rot();
    s.com = X.Pos() + X.Rot().RotateVector(in.Pose().Pos());
    s.m = in.MassMatrix().Mass();
    const Matrix3d R(X.Rot());
    s.I = R * in.Moi() * R.Transposed();
    const Vector3d vo = s.link.WorldLinearVelocity(_ecm).value_or(Vector3d::Zero);
    s.w = s.link.WorldAngularVelocity(_ecm).value_or(Vector3d::Zero);
    s.v_com = vo + s.w.Cross(s.com - s.origin);
  }

  void SnapshotConst(const EntityComponentManager &_ecm)
  {
    double M = 0;
    Vector3d c, v;
    for (auto &l : links_) {
      Fill(l, _ecm);
      M += l.m;
      c += l.m * l.com;
      v += l.m * l.v_com;
    }
    mass_ = M;
    com_ = c / M;
    vcom_ = v / M;
    Isys_ = Matrix3d::Zero;
    for (auto &l : links_) {
      const Vector3d d = l.com - com_;
      const double d2 = d.Dot(d);
      Isys_ = Isys_ + l.I + Matrix3d(d2 - d.X() * d.X(), -d.X() * d.Y(), -d.X() * d.Z(),
                              -d.Y() * d.X(), d2 - d.Y() * d.Y(), -d.Y() * d.Z(),
                              -d.Z() * d.X(), -d.Z() * d.Y(), d2 - d.Z() * d.Z()) * l.m;
    }
  }
  void Snapshot(EntityComponentManager &_ecm) { SnapshotConst(_ecm); }

  // force F applied at world point P (plus a pure torque) on a link
  static void Push(EntityComponentManager &_ecm, const LinkState &l, const Vector3d &F, const Vector3d &P,
                   const Vector3d &tau = Vector3d::Zero)
  {
    // AddWorldWrench applies the force at the link origin: move it to P with the matching torque
    l.link.AddWorldWrench(_ecm, F, tau + (P - l.origin).Cross(F));
  }

  // give every link the velocity of one rigid body (CoM velocity V, angular velocity w) at the end of the
  // coming step: per-link impulse m*dv at its CoM and I*dw, so the joints carry no load and the internal
  // joints keep zero relative velocity. Gravity during the step is cancelled too.
  void SetRigidVelocity(EntityComponentManager &_ecm, const Vector3d &V, const Vector3d &w)
  {
    for (const auto &l : links_) {
      const Vector3d vt = V + w.Cross(l.com - com_);
      const Vector3d F = l.m * ((vt - l.v_com) / dt_ - gravity_);
      const Vector3d tau = l.I * ((w - l.w) / dt_) + l.w.Cross(l.I * l.w);
      Push(_ecm, l, F, l.com, tau);
    }
  }

  // put the board at the start pose and give it velocity (V, w) at the end of this step
  void HoldAtStart(EntityComponentManager &_ecm, const Vector3d &V, const Vector3d &w)
  {
    // tail-strike attitude, tail tip `clearance` above the ground, deck centre over the origin
    const double d2r = M_PI / 180;
    const Quaterniond q = a_.free ? Quaterniond(a_.roll_s * d2r, -a_.pitch_s * d2r, a_.yaw_s * d2r)
                                  : Quaterniond(0, -deck_.pitch0, 0);
    const Vector3d tip(deck_.tail_tip[0], deck_.tail_tip[1], deck_.tail_tip[2]);
    const Vector3d o = a_.free ? Vector3d(0, 0, a_.z_s) : Vector3d(0, 0, clearance_ - q.RotateVector(tip).Z());
    if (V != Vector3d::Zero || w != Vector3d::Zero) {  // the pop itself
      SetRigidVelocity(_ecm, V, w);
      return;
    }
    if (++hold_steps_ > 5) {
      // a soft, critically damped hold on the deck (like the back foot keeping the tail down): it carries the
      // board's weight at the centre of mass and pulls the deck back to the start pose. Smooth, so the IMU
      // reads a clean 1 g during the wind-up.
      const auto &dk = links_[deck_i_];
      const double wn = 50.0, kp = wn * wn, kd = 2 * wn;
      Quaterniond qe = dk.rot * q.Inverse();
      if (qe.W() < 0) qe = Quaterniond(-qe.W(), -qe.X(), -qe.Y(), -qe.Z());
      Vector3d axis;
      double ang;
      qe.AxisAngle(axis, ang);
      const Vector3d F = mass_ * (-gravity_ - kp * (dk.origin - o) - kd * vcom_);
      const Vector3d tau = Isys_ * (-kp * (axis * ang) - kd * dk.w);
      Push(_ecm, dk, F, com_, tau);
      return;
    }
    gz::sim::Model(model_).SetWorldPoseCmd(_ecm, Pose3d(o, q));
    SetRigidVelocity(_ecm, V, w);
  }

  void HoldStill(EntityComponentManager &_ecm, LinkState &l)
  {
    if (l.link.Entity() == gz::sim::kNullEntity) return;
    Fill(l, _ecm);
    if (l.m <= 0) return;
    Push(_ecm, l, l.m * (-l.v_com / dt_ - gravity_), l.com, l.I * (-l.w / dt_));
  }

  // ------------------------------------------------------------------------------------------- the foot
  struct Foot
  {
    bool started{false}, active{false};
    Vector3d P0, v, P, F;
    double t0{0}, t_end{0};
  };

  void StartFoot(double t)
  {
    const auto &dk = links_[deck_i_];
    Vec3 p, n;
    if (!deck_.top_point(a_.xs, a_.ys, p, n)) {
      gzwarn << "[PopFlick] flick start point is off the deck, no flick\n";
      phase_ = Phase::Free;
      foot_.started = true;
      foot_.t_end = t;
      Event("foot_off", t, {{"reason_off_deck", 1}});
      return;
    }
    foot_.P0 = dk.origin + dk.rot.RotateVector(Vector3d(p[0], p[1], p[2]));
    Vector3d hx = dk.rot.RotateVector(Vector3d::UnitX);
    hx.Z(0);
    hx.Normalize();
    const Vector3d hy = Vector3d::UnitZ.Cross(hx);
    const double th = a_.theta * M_PI / 180;
    const Vector3d v_rel = a_.vh * (std::cos(th) * hx - std::sin(th) * hy) + Vector3d(0, 0, a_.vz);
    foot_.v = vcom_ + v_rel;
    foot_.t0 = t;
    foot_.started = true;
    foot_.active = true;
    foot_.P = foot_.P0;
    phase_ = Phase::Contact;
    Event("foot_on", t, {{"x", foot_.P0.X()}, {"y", foot_.P0.Y()}, {"z", foot_.P0.Z()}});
  }

  void FootStep(EntityComponentManager &_ecm, double t)
  {
    const auto &dk = links_[deck_i_];
    const double tau = t - foot_.t0;
    const Vector3d P = foot_.P0 + foot_.v * tau + 0.5 * gravity_ * tau * tau;
    const Vector3d Vf = foot_.v + gravity_ * tau;
    foot_.P = P;
    const Vector3d p = dk.rot.RotateVectorReverse(P - dk.origin);  // foot in the deck frame
    Vec3 pt, n;
    bool touching = false;
    Vector3d F = Vector3d::Zero;
    if (deck_.top_point(p.X(), p.Y(), pt, n)) {
      const Vector3d ptv(pt[0], pt[1], pt[2]), nv(n[0], n[1], n[2]);
      const double depth = (ptv - p).Dot(nv);
      if (depth > -1e-4 && depth < max_press_) {
        const Vector3d nw = dk.rot.RotateVector(nv);
        const Vector3d vpt = (dk.v_com - dk.w.Cross(dk.com - dk.origin)) + dk.w.Cross(P - dk.origin);
        const Vector3d vrel = Vf - vpt;
        const double vn = vrel.Dot(nw);
        const double Fn = std::max(0.0, k_leg_ * std::max(depth, 0.0) - c_leg_ * vn);
        const Vector3d vt = vrel - vn * nw;
        const Vector3d Ft = a_.mu * Fn * vt / std::sqrt(vt.Dot(vt) + v_eps_ * v_eps_);
        F = -Fn * nw + Ft;
        touching = depth > 0 || tau < 0.002;
      }
    }
    if (!touching && tau > 0.002) {
      foot_.active = false;
      foot_.t_end = t;
      foot_.F = Vector3d::Zero;
      phase_ = Phase::Free;
      Event("foot_off", t, {{"contact_s", t_contact_}, {"peak_F", peak_F_}});
      return;
    }
    foot_.F = F;
    if (F != Vector3d::Zero) {
      Push(_ecm, dk, F, P);
      impulse_ += F * dt_;
      peak_F_ = std::max(peak_F_, F.Length());
      t_contact_ += dt_;
    }
  }

  // ------------------------------------------------------------------------------------------- result
  void Score(double t)
  {
    scored_ = true;
    const auto &dk = links_[deck_i_];
    const Matrix3d R(dk.rot);
    const Vector3d xb(R(0, 0), R(1, 0), R(2, 0)), zb(R(0, 2), R(1, 2), R(2, 2));
    const double tr = R(0, 0) + R(1, 1) + R(2, 2);
    const double err = std::acos(std::clamp((tr - 1) / 2, -1.0, 1.0)) * 180 / M_PI;
    const double dz = com_.Z() - com0_.Z();
    const double dzb = (a_.free ? a_.cvz : a_.v0) * a_.T + 0.5 * gravity_.Z() * a_.T * a_.T;
    const Vector3d dxy(com_.X() - com0_.X(), com_.Y() - com0_.Y(), 0);
    const bool caught = a_.catch_on && err < catch_max_err_;
    // angular momentum about the CoM and inertia, in deck axes (diagnostics)
    Vector3d L;
    for (const auto &l : links_) L += l.I * l.w + l.m * (l.com - com_).Cross(l.v_com - vcom_);
    const Matrix3d Rt = R.Transposed();
    const Matrix3d Ib = Rt * Isys_ * R;
    const Vector3d Lb = Rt * L, wb = Rt * dk.w;
    Event("catch", t, {{"err", err}, {"roll_turns", roll_ * 0.5 / M_PI}, {"shove_turns", yaw_ * 0.5 / M_PI},
                       {"nose_pitch", std::asin(std::clamp(xb.Z(), -1.0, 1.0)) * 180 / M_PI},
                       {"heading", std::atan2(xb.Y(), xb.X()) * 180 / M_PI},
                       {"tilt", std::acos(std::clamp(zb.Z(), -1.0, 1.0)) * 180 / M_PI},
                       {"dz", dz}, {"dz_extra", dz - dzb}, {"drift", dxy.Length()},
                       {"drift_x", dxy.X()}, {"drift_y", dxy.Y()}, {"vz_end", vcom_.Z()},
                       {"impulse_x", impulse_.X()}, {"impulse_y", impulse_.Y()}, {"impulse_z", impulse_.Z()},
                       {"peak_F", peak_F_}, {"t_contact", t_contact_}, {"caught", caught ? 1.0 : 0.0},
                       {"Ixx", Ib(0, 0)}, {"Iyy", Ib(1, 1)}, {"Izz", Ib(2, 2)}, {"Lx", Lb.X()}, {"Ly", Lb.Y()},
                       {"Lz", Lb.Z()}, {"wx", wb.X()}, {"wy", wb.Y()}, {"wz", wb.Z()}});
    if (foot_.active) {  // still pressing at the catch: stop
      foot_.active = false;
      foot_.t_end = t;
    }
    phase_ = caught ? Phase::Caught : Phase::Free;
  }

  void Event(const std::string &name, double t, const std::vector<std::pair<std::string, double>> &kv)
  {
    std::ostringstream sim;
    sim.precision(10);
    sim << sim_now_;
    std::string s = "event=" + name + " id=" + a_.id + " t=" + fmt(t) + " sim=" + sim.str();
    for (const auto &p : kv) s += " " + p.first + "=" + fmt(p.second);
    gz::msgs::StringMsg m;
    m.set_data(s);
    pub_events_.Publish(m);
    gzdbg << "[PopFlick] " << s << "\n";
  }

  // ------------------------------------------------------------------------------------------- data
  DeckSurface deck_;
  Entity world_{gz::sim::kNullEntity}, model_{gz::sim::kNullEntity}, foot_model_{gz::sim::kNullEntity};
  std::string model_name_, link_name_, foot_model_name_;
  std::vector<LinkState> links_;
  LinkState foot_link_;
  size_t deck_i_{0};
  Phase phase_{Phase::WaitModel};
  Attempt a_;
  std::optional<Attempt> pending_;
  std::mutex cmd_mutex_;
  Foot foot_;

  double k_leg_{5000}, c_leg_{60}, max_press_{0.15}, v_eps_{0.02}, clearance_{0.001};
  double catch_kp_{3600}, catch_kd_{120}, catch_max_err_{45}, catch_hold_{0.6}, after_{0.8};
  double dt_{0.001}, t_ready_{0}, t_launch_{1e9}, pub_period_{0.001}, next_pub_{0};
  bool launched_{false}, scored_{false};
  int hold_steps_{0};
  bool send_ready_{false};
  std::vector<std::pair<std::string, double>> ready_kv_;
  double roll_{0}, yaw_{0}, heading_prev_{std::nan("")}, peak_F_{0}, t_contact_{0}, mass_{0}, sim_now_{0};
  Vector3d gravity_{0, 0, -9.81}, com_, vcom_, com0_, impulse_;
  Matrix3d Isys_;

  gz::transport::Node node_;
  gz::transport::Node::Publisher pub_events_, pub_truth_, pub_foot_, pub_foot_pose_;
};

}  // namespace skateboard_sim

GZ_ADD_PLUGIN(skateboard_sim::PopFlick, gz::sim::System, skateboard_sim::PopFlick::ISystemConfigure,
              skateboard_sim::PopFlick::ISystemPreUpdate, skateboard_sim::PopFlick::ISystemPostUpdate)
GZ_ADD_PLUGIN_ALIAS(skateboard_sim::PopFlick, "skateboard_sim::PopFlick")
