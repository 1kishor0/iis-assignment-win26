% offline_world.pl
% -----------------------------------------------------------------------------
% In the Binder lab, demo.py (setup_demo) fills the knowledge base before kb.pl
% is loaded:
%   - container/1, drawer/1, fridge/1, openState/2, closeState/2, state/2
%     come from the semantic world (the views found in dlr_kitchen.urdf)
%   - container_articulation/3 is a Python function (handle + joint of a container)
%   - traj_open_container/4, add_init_pose/0, execute/0, add_open_container/5,
%     giskard_project_eval/0 call Giskard (motion planning in projection)
%
% I can't run ROS/Giskard outside the Binder, so this file writes the same
% facts by hand (names taken from dlr_kitchen.urdf, values from demo.py) and
% replaces the Giskard calls with "true", i.e. I assume the projected motion
% succeeds. The rules in kb.pl are the original, unchanged.
% -----------------------------------------------------------------------------

:- dynamic container/1, drawer/1, fridge/1, openState/2, closeState/2, state/2.

% --- what load_container() asserts (drawers open to 0.2 m, fridge door to 0.8 rad)
drawer(D) :- member(D, [drawer_01, drawer_02, drawer_03, drawer_04, drawer_05, drawer_06, oven_drawer]).
fridge(fridge).

container(C) :- fridge(C).
container(C) :- drawer(C).

openState(C, 0.8) :- fridge(C).
openState(C, 0.2) :- drawer(C).
closeState(C, 0)  :- container(C).
state(C, closed)  :- container(C).     % at the start everything is closed

% --- what container_articulation() returns: handle link + joint that moves it
container_articulation(fridge, fridge_door_handle, fridge_door_joint).
container_articulation(D, Handle, Joint) :-
    drawer(D),
    atom_concat(D, '_handle', Handle),
    atom_concat(D, '_joint', Joint).

% --- Giskard calls, replaced by "the projection worked"
traj_open_container(_Motion, _Joint, _Goal, _Handle).
add_init_pose.
execute.
add_open_container(_Motion, _Joint, _Goal, _Handle, _Gripper).
giskard_project_eval.

:- consult(kb).
