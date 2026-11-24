% run_query.pl
% Small helper so the notebook can run a query and print every solution
% in the same style as the Binder lab ({'Var': value, ...}).
%   swipl -q -g "consult('rules/run_query'), run(\"taskRequest(R, S).\"), halt"

:- consult(offline_world).

run(QueryString) :-
    term_string(Goal, QueryString, [variable_names(Bindings)]),
    format("Query: ~w~n", [QueryString]),
    (   forall(call(Goal), print_solution(Bindings))
    ->  true ; true ),
    format("No more solutions.~n").

print_solution(Bindings) :-
    findall(S, (member(Name=Value, Bindings), format(string(S), "'~w': ~q", [Name, Value])), Parts),
    atomic_list_concat(Parts, ', ', Line),
    format("{~w}~n", [Line]).
